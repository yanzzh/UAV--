"""
TS-GNN 路由智能体。

这个文件对应论文中的“第一阶段：基于 TS-GNN/DDQN 的逐跳路由决策”。

整体数据流：
    EnhancedRoutingEnv.prepare_decision_observation()
        -> 生成当前局部图观测 obs
        -> TSGNNRouterNet.forward(obs)
        -> 输出每个候选邻居动作的 Q 值
        -> TSGNNRouterAgent.select_action()
        -> 选择下一跳节点

这里的模型不是一次性输出完整路径，而是在每个当前节点处做一次“下一跳选择”。
完整路径由环境 step() 多次推进自然形成。
"""

import math
import os
import random
from collections import deque, namedtuple
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

GraphTransition = namedtuple(
    "GraphTransition",
    ("obs", "action", "next_obs", "reward", "discount_steps", "survival_prob"),
    defaults=(1, 1.0),
)


def local_deadline_action(obs):
    """Exploration teacher using exactly the network's observed local features.

    No environment object, route oracle or future outcome is consulted. Distances
    and costs use shared normalizations, so feasibility comparisons need no
    hidden absolute topology or packet information.
    """
    valid = [int(a) for a in np.flatnonzero(obs['candidate_mask'])]
    if not valid:
        return 0
    nodes, edges = obs['node_features'], obs['edge_features']
    distance, budget = float(nodes[0, 5]), max(float(nodes[0, 6]), 1e-6)
    has_load_features = nodes.shape[1] >= 13 and edges.shape[2] >= 9
    raw_costs = [max(float(edges[0, int(obs['candidate_node_indices'][a]), 1]), 1e-6) for a in valid]
    local_service_unit = float(np.median(raw_costs)) if raw_costs else 0.02
    choices = []
    for action in valid:
        node = int(obs['candidate_node_indices'][action])
        cost = max(float(edges[0, node, 1]), 1e-6)
        if has_load_features:
            rx_busy_ratio = max(float(nodes[node, 12]), 0.0)
            rx_queue_norm = max(float(nodes[node, 4]), 0.0)
            # queue_norm is normalized by queue_state_norm (20.0); scale to local queue wait estimate.
            cost = cost + rx_busy_ratio + rx_queue_norm * 20.0 * local_service_unit
        progress = distance-float(nodes[node, 5])
        risk = -math.log(max(float(edges[0, node, 2]), 1e-6))
        choices.append(dict(action=action, cost=cost, progress=progress, risk=risk,
                            goal=bool(nodes[node, 8])))
    goals = [c for c in choices if c['goal'] and c['cost'] <= budget]
    if goals:
        return min(goals, key=lambda c: (c['risk'], c['cost'], c['action']))['action']
    forward = [c for c in choices if c['progress'] > 1e-6]
    if not forward:
        return max(choices, key=lambda c: (c['progress'], -c['action']))['action']
    feasible = [c for c in forward if c['progress']/c['cost'] >= distance/budget]
    if feasible:
        return min(feasible, key=lambda c: (c['risk']/c['progress'], -c['progress']/c['cost'], c['action']))['action']
    return max(forward, key=lambda c: (c['progress']/c['cost'], c['progress'], -c['action']))['action']


class GraphReplayBuffer:
    """DDQN 经验回放池。

    每条样本保存当前图观测、动作、下一图观测和即时奖励。
    训练时从这里随机采样 mini-batch，降低连续交互样本之间的相关性，
    让 Q 网络更稳定地学习不同拓扑状态下的路由经验。
    """

    def __init__(self, capacity: int):
        self.memory = deque(maxlen=capacity)

    def push(self, *args):
        self.memory.append(GraphTransition(*args))

    def sample(self, batch_size: int):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class GraphMessageLayer(nn.Module):
    """一层图消息传递网络。

    输入是节点隐藏表示、边隐藏表示和 mask。该层通过 attention 聚合邻居消息，
    让每个节点的表示融合周围链路质量、邻居状态和拓扑结构信息。
    """

    def __init__(self, hidden_dim: int, direction: str = 'incoming'):
        super().__init__()
        if direction not in ('incoming', 'outgoing'):
            raise ValueError(f"direction must be 'incoming' or 'outgoing', got {direction}")
        self.direction = direction
        self.msg_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.attn_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, node_h, edge_h, edge_mask, node_mask):
        batch_size, num_nodes, hidden_dim = node_h.shape
        edge_mask = edge_mask * node_mask.unsqueeze(2) * node_mask.unsqueeze(1)

        # 构造所有有向边 (src -> dst) 的端点表示: dim 1 = src, dim 2 = dst。
        sender_h = node_h.unsqueeze(2).expand(batch_size, num_nodes, num_nodes, hidden_dim)
        receiver_h = node_h.unsqueeze(1).expand(batch_size, num_nodes, num_nodes, hidden_dim)

        # 对真实存在的边计算注意力权重；不存在的边用极小值屏蔽。
        attn_input = torch.cat([sender_h, receiver_h, edge_h], dim=-1)
        attn_logits = self.attn_mlp(attn_input).squeeze(-1)
        attn_logits = attn_logits.masked_fill(edge_mask == 0, -1e9)
        if self.direction == 'outgoing':
            # Backward-DP value propagation: aggregate outgoing edges (u -> v) and successor v into u.
            attn = torch.softmax(attn_logits, dim=2) * edge_mask
            msg_input = torch.cat([receiver_h, edge_h], dim=-1)
            messages = self.msg_mlp(msg_input)
            aggregated = (attn.unsqueeze(-1) * messages).sum(dim=2)
        else:
            # Legacy incoming aggregation: aggregate incoming edges (src -> dst) into dst.
            attn = torch.softmax(attn_logits, dim=1) * edge_mask
            msg_input = torch.cat([sender_h, edge_h], dim=-1)
            messages = self.msg_mlp(msg_input)
            aggregated = (attn.unsqueeze(-1) * messages).sum(dim=1)

        # 残差更新，避免多层消息传递后节点原始信息完全丢失。
        updated = self.update_mlp(torch.cat([node_h, aggregated], dim=-1))
        updated = self.norm(node_h + updated)
        updated = updated * node_mask.unsqueeze(-1)
        return updated


class TSGNNRouterNet(nn.Module):
    """TS-GNN 路由 Q 网络。

    输入是环境构造的局部图观测：
        node_features: 局部图节点特征
        edge_features: 局部图边/链路特征
        candidate_mask: 当前节点有哪些可选邻居动作
        candidate_node_indices: 每个动作对应局部图里的哪个候选节点

    输出是每个候选动作的 Q 值。Q 值越大，表示模型越倾向于把该邻居
    作为下一跳。模型只负责“当前节点下一跳选择”，完整路径由多次
    forward + env.step 逐跳生成。
    """

    def __init__(self, node_feature_dim: int, edge_feature_dim: int,
                 hidden_dim: int, num_actions: int, num_layers: int = 3,
                 message_direction: str = 'incoming'):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.layers = nn.ModuleList([
            GraphMessageLayer(hidden_dim, direction=message_direction) for _ in range(num_layers)
        ])
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.num_actions = num_actions

    def forward(self, obs_batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """计算每个候选下一跳动作的 Q 值。"""
        node_features = obs_batch['node_features']
        node_mask = obs_batch['node_mask']
        edge_features = obs_batch['edge_features']
        edge_mask = obs_batch['edge_mask']
        candidate_mask = obs_batch['candidate_mask']
        candidate_node_indices = obs_batch['candidate_node_indices']
        num_actions = candidate_mask.size(1)

        # 1. 将原始节点/边特征编码到统一 hidden_dim 空间。
        node_h = self.node_encoder(node_features)
        edge_h = self.edge_encoder(edge_features)

        # 2. 多层图消息传递，让节点表示融合局部拓扑和链路信息。
        for layer in self.layers:
            node_h = layer(node_h, edge_h, edge_mask, node_mask)

        # 3. 环境约定局部图第 0 个节点是当前路由节点。
        graph_context = node_h[:, 0, :]
        candidate_indices = candidate_node_indices.clamp(min=0)

        # 4. 取出每个候选动作对应的候选下一跳节点表示。
        candidate_node_h = torch.gather(
            node_h,
            1,
            candidate_indices.unsqueeze(-1).expand(-1, -1, node_h.size(-1))
        )

        # 5. 取出“当前节点 -> 候选下一跳”的边表示。
        current_to_all_edge_h = edge_h[:, 0, :, :]
        candidate_edge_h = torch.gather(
            current_to_all_edge_h,
            1,
            candidate_indices.unsqueeze(-1).expand(-1, -1, current_to_all_edge_h.size(-1))
        )

        # 6. 对每个动作打分：当前上下文 + 候选节点 + 当前到候选节点的链路。
        context_h = graph_context.unsqueeze(1).expand(-1, num_actions, -1)
        score_input = torch.cat([context_h, candidate_node_h, candidate_edge_h], dim=-1)
        q_values = self.score_head(score_input).squeeze(-1)

        # 7. 屏蔽无效动作，避免 argmax 选到 padding 邻居。
        q_values = q_values.masked_fill(candidate_mask == 0, -1e9)
        return q_values


class TSGNNRouterAgent:
    """TS-GNN + DDQN 路由智能体。

    包含 policy_net、target_net、经验回放池和优化器。

    训练时使用 epsilon-greedy：
        早期更多随机探索；
        后期逐渐依赖 Q 网络选择下一跳。

    评估和 FRER 模块调用时通常使用 greedy Q 值，不再随机探索。
    """

    def __init__(self, config: Optional[Dict] = None):
        default_config = {
            'node_feature_dim': 11,
            'edge_feature_dim': 7,
            'action_dim': 8,
            'hidden_dim': 256,
            'num_layers': 3,
            'message_direction': 'incoming',
            'rb_survival': False,
            'rb_time_penalty': False,
            'gamma': 0.995,
            'lr': 1e-4,
            'batch_size': 128,
            'memory_size': 50000,
            'eps_start': 1.0,
            'eps_end': 0.05,
            'eps_decay': 12000,
            'tau': 0.005,
            'train_start_size': 256,
            'optimize_interval': 1,
        }
        self.config = {**default_config, **(config or {})}
        prior_prob = self.config.get('exploration_prior_prob', 0.0)
        if not isinstance(prior_prob, (float, int)) or not np.isfinite(prior_prob) or not 0 <= prior_prob <= 1:
            raise ValueError('exploration_prior_prob must be in [0,1]')
        if self.config.get('use_per') or self.config.get('use_dueling'):
            raise ValueError('PER and Dueling are not implemented in this TS-GNN baseline')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if self.device.type == 'cpu':
            cpu_threads = max(1, min(8, os.cpu_count() or 1))
            torch.set_num_threads(cpu_threads)
            try:
                torch.set_num_interop_threads(max(1, min(4, cpu_threads)))
            except RuntimeError:
                pass

        self._build_networks_and_optimizer()
        self.memory = GraphReplayBuffer(self.config['memory_size'])
        self.steps_done = 0

    def _build_networks_and_optimizer(self):
        """构建 policy 网络、target 网络和优化器。"""
        direction = self.config.get('message_direction', 'incoming')
        self.policy_net = TSGNNRouterNet(
            self.config['node_feature_dim'],
            self.config['edge_feature_dim'],
            self.config['hidden_dim'],
            self.config['action_dim'],
            num_layers=self.config['num_layers'],
            message_direction=direction,
        ).to(self.device)
        self.target_net = TSGNNRouterNet(
            self.config['node_feature_dim'],
            self.config['edge_feature_dim'],
            self.config['hidden_dim'],
            self.config['action_dim'],
            num_layers=self.config['num_layers'],
            message_direction=direction,
        ).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.config['lr'])

    def _obs_to_tensor(self, obs: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        """把单个 numpy 图观测转成带 batch 维度的 torch Tensor。"""
        return {
            'node_features': torch.from_numpy(np.ascontiguousarray(obs['node_features'])).to(self.device).unsqueeze(0),
            'node_mask': torch.from_numpy(np.ascontiguousarray(obs['node_mask'])).to(self.device).unsqueeze(0),
            'edge_features': torch.from_numpy(np.ascontiguousarray(obs['edge_features'])).to(self.device).unsqueeze(0),
            'edge_mask': torch.from_numpy(np.ascontiguousarray(obs['edge_mask'])).to(self.device).unsqueeze(0),
            'candidate_mask': torch.from_numpy(np.ascontiguousarray(obs['candidate_mask'])).to(self.device).unsqueeze(0),
            'candidate_node_indices': torch.from_numpy(np.ascontiguousarray(obs['candidate_node_indices'])).to(self.device).unsqueeze(0),
        }

    def _batch_obs(self, obs_list: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
        """把 replay buffer 采样出的多个图观测堆叠成一个 batch。"""
        return {
            'node_features': torch.from_numpy(np.ascontiguousarray(np.stack([obs['node_features'] for obs in obs_list]))).to(self.device),
            'node_mask': torch.from_numpy(np.ascontiguousarray(np.stack([obs['node_mask'] for obs in obs_list]))).to(self.device),
            'edge_features': torch.from_numpy(np.ascontiguousarray(np.stack([obs['edge_features'] for obs in obs_list]))).to(self.device),
            'edge_mask': torch.from_numpy(np.ascontiguousarray(np.stack([obs['edge_mask'] for obs in obs_list]))).to(self.device),
            'candidate_mask': torch.from_numpy(np.ascontiguousarray(np.stack([obs['candidate_mask'] for obs in obs_list]))).to(self.device),
            'candidate_node_indices': torch.from_numpy(np.ascontiguousarray(np.stack([obs['candidate_node_indices'] for obs in obs_list]))).to(self.device),
        }

    def select_action(self, obs: Dict[str, np.ndarray], training: bool = True) -> int:
        """根据当前局部图观测选择下一跳动作。

        training=True 时执行 epsilon-greedy 探索；
        training=False 时直接选择 Q 值最大的候选邻居。
        """
        eps_threshold = self.config['eps_end'] + (
            self.config['eps_start'] - self.config['eps_end']
        ) * math.exp(-1.0 * self.steps_done / self.config['eps_decay'])
        if training:
            self.steps_done += 1

        candidate_mask = obs['candidate_mask'] > 0
        valid_actions = np.where(candidate_mask)[0]
        if len(valid_actions) == 0:
            # 没有有效邻居时返回 0，后续由环境 step() 按无效动作/无邻居处理。
            return 0

        if training and random.random() < eps_threshold:
            prior_prob = self.config.get('exploration_prior_prob', 0.0)
            if prior_prob > 0 and random.random() < prior_prob:
                return local_deadline_action(obs)
            return int(np.random.choice(valid_actions))

        with torch.inference_mode():
            obs_tensor = self._obs_to_tensor(obs)
            q_values = self.policy_net(obs_tensor)
            return int(q_values.argmax(dim=1).item())

    def predict_q_values(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """推理接口：返回当前观测下所有动作的Q值（不进行epsilon探索，不增加steps_done）。"""
        with torch.inference_mode():
            obs_tensor = self._obs_to_tensor(obs)
            q_values = self.policy_net(obs_tensor).squeeze(0)
            return q_values.detach().cpu().numpy().astype(np.float32, copy=False)

    def store_transition(self, obs, action, next_obs, reward, discount_steps=1, survival_prob=1.0):
        """保存一次路由交互经验。"""
        if not isinstance(discount_steps, (int, np.integer)) or discount_steps < 1:
            raise ValueError('discount_steps must be a positive integer')
        surv = float(survival_prob)
        if not np.isfinite(surv) or not 0.0 <= surv <= 1.0:
            raise ValueError('survival_prob must be in [0, 1]')
        self.memory.push(obs, action, next_obs, reward, discount_steps, surv)

    def optimize_model(self):
        """执行一次 DDQN 参数更新。

        Double DQN 的关键点：
            policy_net 负责选择下一状态的最优动作；
            target_net 负责评估该动作的目标 Q 值。
        这样可以减轻普通 DQN 的 Q 值过估计问题。
        """
        min_train_size = max(self.config['batch_size'], self.config.get('train_start_size', self.config['batch_size']))
        if len(self.memory) < min_train_size:
            return None

        transitions = self.memory.sample(self.config['batch_size'])
        batch = GraphTransition(*zip(*transitions))

        # 当前状态 batch。若某些样本没有任何候选动作，则过滤掉。
        obs_batch = self._batch_obs(list(batch.obs))
        valid_current_mask = obs_batch['candidate_mask'].sum(dim=1) > 0
        if not valid_current_mask.any():
            return None

        obs_batch = {
            key: value[valid_current_mask] for key, value in obs_batch.items()
        }
        filtered_actions = [action for action, keep in zip(batch.action, valid_current_mask.tolist()) if keep]
        filtered_rewards = [reward for reward, keep in zip(batch.reward, valid_current_mask.tolist()) if keep]
        filtered_next_obs = [next_obs for next_obs, keep in zip(batch.next_obs, valid_current_mask.tolist()) if keep]
        discount_steps = torch.tensor([steps for steps, keep in zip(batch.discount_steps, valid_current_mask.tolist()) if keep],
                                      dtype=torch.float32, device=self.device)
        survival_probs = torch.tensor([surv for surv, keep in zip(batch.survival_prob, valid_current_mask.tolist()) if keep],
                                      dtype=torch.float32, device=self.device)

        batch_size = len(filtered_actions)
        action_batch = torch.tensor(filtered_actions, dtype=torch.long, device=self.device).unsqueeze(1)
        reward_batch = torch.tensor(filtered_rewards, dtype=torch.float32, device=self.device)

        non_final_mask = torch.tensor([next_obs is not None for next_obs in filtered_next_obs], dtype=torch.bool, device=self.device)
        non_final_next_obs = [next_obs for next_obs in filtered_next_obs if next_obs is not None]

        state_action_values = self.policy_net(obs_batch).gather(1, action_batch).squeeze(1)
        next_state_values = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            if non_final_next_obs:
                next_obs_batch = self._batch_obs(non_final_next_obs)
                valid_next_mask = next_obs_batch['candidate_mask'].sum(dim=1) > 0
                next_q = torch.zeros(len(non_final_next_obs), dtype=torch.float32, device=self.device)

                if valid_next_mask.any():
                    valid_next_obs_batch = {
                        key: value[valid_next_mask] for key, value in next_obs_batch.items()
                    }
                    # Double DQN:
                    # policy_net 选择下一动作，target_net 评估该动作的价值。
                    next_actions = self.policy_net(valid_next_obs_batch).argmax(dim=1, keepdim=True)
                    next_q_valid = self.target_net(valid_next_obs_batch).gather(1, next_actions).squeeze(1)
                    next_q[valid_next_mask] = next_q_valid

                next_state_values[non_final_mask] = next_q

        # Bellman 目标：
        # 标准模式: r + gamma^k * Q_target(s', argmax Q_policy(s'))
        # RB 生存概率模式: p_surv * (r + gamma^k * clamp(Q_target, 0, 100))，
        # 直接解析期望链路随机丢包，Q(s,a) 对应端到端按时送达概率估计（0~100）。
        # rb_time_penalty 模式下目标下界放宽到 -100，允许"必超时等待"显式负目标。
        if self.config.get('rb_survival', False):
            target_lo = -100.0 if self.config.get('rb_time_penalty', False) else 0.0
            next_state_values = torch.clamp(next_state_values, min=target_lo, max=100.0)
            expected_q_values = survival_probs * (
                reward_batch + (self.config['gamma'] ** discount_steps) * next_state_values
            )
            expected_q_values = torch.clamp(expected_q_values, min=target_lo, max=100.0)
        else:
            expected_q_values = reward_batch + self.config['gamma'] ** discount_steps * next_state_values
            expected_q_values = torch.clamp(expected_q_values, min=-200.0, max=200.0)
        loss = F.smooth_l1_loss(state_action_values, expected_q_values)

        # Huber loss + 梯度裁剪可以降低异常奖励/困难拓扑带来的训练震荡。
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def update_target_network(self):
        """软更新 target 网络。
        tau 越小，target_net 跟随 policy_net 越慢，训练越稳定但响应也越慢。
        """
        for target_param, local_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(
                self.config['tau'] * local_param.data + (1.0 - self.config['tau']) * target_param.data
            )

    def save(self, path: str):
        """保存模型权重、优化器状态、探索步数和配置。"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps_done': self.steps_done,
            'config': self.config,
        }, path)

    def load(self, path: str):
        """加载模型。

        如果 checkpoint 中的网络结构参数与当前 agent 不一致，先重建网络，
        再加载权重。这样可以兼容 hidden_dim、num_layers 等配置变化。
        """
        checkpoint = torch.load(path, map_location=self.device)
        checkpoint_config = checkpoint.get('config', {})

        architecture_keys = [
            'node_feature_dim', 'edge_feature_dim', 'action_dim',
            'hidden_dim', 'num_layers', 'message_direction', 'lr',
        ]
        need_rebuild = any(
            key in checkpoint_config and checkpoint_config[key] != self.config.get(key)
            for key in architecture_keys
        )

        if checkpoint_config:
            self.config.update(checkpoint_config)

        if need_rebuild:
            self._build_networks_and_optimizer()

        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps_done = checkpoint.get('steps_done', 0)
