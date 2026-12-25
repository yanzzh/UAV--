"""
TS-GNN-Router 训练脚本。

这个文件是第一阶段“基于 TS-GNN/DDQN 的路由路径选择”的训练入口。
核心流程是：
    1. EnhancedRoutingEnv 生成随机无人机拓扑和当前路由状态；
    2. 环境把当前节点附近的局部拓扑编码成图观测 obs；
    3. TSGNNRouterAgent 根据 obs 选择一个下一跳邻居；
    4. env.step(action) 推进一步路由过程并返回奖励；
    5. 经验写入 replay buffer，用 DDQN 更新 TS-GNN 的 Q 值网络。

注意：训练阶段仍然是“单路径逐跳路由”。多路径、静态 FRER、局部 FRER
主要作为评估/验证接口接入，用来观察第一阶段模型在后续机制中的表现。
"""
import json
import os
import random
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from common.flow import generate_flows
from common.packet import Packet
from stage1_routing.packet_route_simulator import PacketRouteSimulator
from stage2_frer.frer_manager import FRERManager
from stage2_frer.frer_packet_simulator import FRERPacketSimulator
from stage2_frer.dynamic_frer_simulator import simulate_local_frer
from stage2_frer.mp_gnn_router import MultiPathGNNRouter
from stage2_frer.scheduler import SlotScheduler
from stage1_routing.ts_gnn_router import TSGNNRouterAgent
from stage1_routing.experiment_protocol import selection_key


class GNNTrainingConfig:
    """训练总配置。

    这里集中管理环境参数、模型参数、训练轮数、评估开关和保存路径。
    后续如果要做论文对比实验，优先在这里调整参数，避免散落到各个函数里。
    """

    def __init__(self):

        # 环境配置：决定无人机网络规模、通信半径、局部图观测大小和单次路由最大步数。
        self.env_config = {
            'num_nodes': 40,
            'area_size': 10000.0,
            'comm_range': 2000.0,
            'max_neighbors': 8,
            'graph_max_nodes': 25,
            'graph_node_feature_dim': 11,
            'graph_edge_feature_dim': 7,
            'max_steps': 30,
            'node_speed_range': (10, 30),
            'service_class': ServiceClass.REAL_TIME,
            'deadline': 350.0,
            'default_packet_size_bits': 12000,
            'enable_time_driven_mobility': True,
            'no_neighbor_wait_ms': 5.0,
        }

        # 智能体配置：决定 TS-GNN 网络结构和 DDQN 学习参数。
        # action_dim 必须和 max_neighbors 对齐，因为每个动作对应一个候选邻居。
        self.agent_config = {
            'node_feature_dim': 11,
            'edge_feature_dim': 7,
            'action_dim': 8,
            'hidden_dim': 96,
            'num_layers': 1,
            'gamma': 0.995,
            'lr': 1e-4,
            'batch_size': 8,
            'memory_size': 30000,
            'eps_start': 1.0,
            'eps_end': 0.05,
            'eps_decay': 12000,
            'tau': 0.005,
            'train_start_size': 1024,
            'optimize_interval': 12,
        }
        # 训练规模。调试时可以临时改小，正式实验建议使用较大的 episode 数。
        # self.num_episodes = 500
        # self.eval_interval = 50
        # self.eval_episodes = 10
        self.num_episodes = 3000
        self.eval_interval = 20
        self.eval_episodes = 5
        self.save_interval = 20
        self.log_interval = 5

        # 评估阶段可选多路径/FRER模式。这里不会改变第一阶段的训练目标，
        # 只是周期性调用模型，看它在候选路径和复制消除机制中的表现。
        self.enable_multi_path_eval = False
        self.enable_frer_eval = False
        # 学习主线默认只看局部动态 FRER。静态 FRER 保留为论文对比接口，需要时改成 True。
        self.enable_static_frer_eval = False
        self.enable_local_frer_eval = False
        self.multi_path_beam_width = 3
        self.multi_path_topk_paths = 5
        self.use_multi_path_score_for_selection = True
        self.packet_size_bits = 12000
        self.frer_packet_size_bits = 12000
        self.frer_reliability_target = 0.98
        self.frer_max_replication_degree = 2
        self.frer_link_risk_threshold = 0.35
        self.scheduler_num_slots = 10
        self.scheduler_slot_duration_ms = 1.0

        self.exp_name = f"ts_gnn_router_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.save_dir = os.path.join(script_dir, 'experiments', self.exp_name)
        self.checkpoint_dir = os.path.join(self.save_dir, 'checkpoints')
        self.log_dir = os.path.join(self.save_dir, 'logs')

    def create_dirs(self):
        """创建实验输出目录，包括 checkpoint 和 TensorBoard 日志目录。"""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

    def save_config(self):
        """把本次训练配置保存成 config.json。

        论文实验最怕“跑完忘了当时参数是什么”，所以每次训练开始时先固化配置。
        ServiceClass 是枚举对象，写入 JSON 前需要转成字符串名称。
        """
        config_dict = {
            'simulation': {
                'revision': self.env_config.get('simulation_revision', 'time_queue_v2'),
                'propagation_speed_m_per_ms': 300000.0,
                'queue_reference_ms': self.env_config.get('queue_reference_ms', 10.0),
                'queue_model': 'elapsed_time_fluid_service_poisson_arrival',
                'link_loss_sampling': self.env_config.get('sample_link_loss', False),
            },
            'algorithm': {
                'encoder': 'attention_message_passing',
                'learner': 'double_dqn',
                'q_head': 'direct_candidate_score',
                'replay': 'uniform',
                'target_clip': [-200.0, 200.0],
            },
            'env_config': self.env_config.copy(),
            'agent_config': self.agent_config.copy(),
            'training': {
                'selection_rule': 'on_time_success_negative_delay_negative_hops',
                'validation_seed_base': getattr(self, 'validation_seed_base', 100000),
                'training_deadlines_ms': list(getattr(self, 'training_deadlines_ms', [])),
                'num_episodes': self.num_episodes,
                'eval_interval': self.eval_interval,
                'eval_episodes': self.eval_episodes,
                'save_interval': self.save_interval,
                'log_interval': self.log_interval,
                'enable_multi_path_eval': self.enable_multi_path_eval,
                'enable_frer_eval': self.enable_frer_eval,
                'enable_static_frer_eval': self.enable_static_frer_eval,
                'enable_local_frer_eval': self.enable_local_frer_eval,
                'multi_path_beam_width': self.multi_path_beam_width,
                'multi_path_topk_paths': self.multi_path_topk_paths,
                'use_multi_path_score_for_selection': self.use_multi_path_score_for_selection,
                'packet_size_bits': self.packet_size_bits,
                'frer_packet_size_bits': self.frer_packet_size_bits,
                'frer_reliability_target': self.frer_reliability_target,
                'frer_max_replication_degree': self.frer_max_replication_degree,
                'frer_link_risk_threshold': self.frer_link_risk_threshold,
                'scheduler_num_slots': self.scheduler_num_slots,
                'scheduler_slot_duration_ms': self.scheduler_slot_duration_ms,
            }
        }
        config_dict['env_config']['service_class'] = self.env_config['service_class'].name
        with open(os.path.join(self.save_dir, 'config.json'), 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=4)


class GNNTrainer:
    """TS-GNN 路由训练控制器。

    它负责把环境、DDQN 智能体、候选多路径搜索器、FRER 管理器和时隙调度器组装起来。
    第一阶段真正参与学习的是 self.env 与 self.agent；其余模块主要用于阶段性评估。
    """

    def __init__(self, config: GNNTrainingConfig):
        self.config = config
        self.config.create_dirs()

        # 路由环境：维护拓扑、源/目的节点、当前节点、路径历史、链路质量和奖励函数。
        self.env = EnhancedRoutingEnv(config.env_config)
        self.config.env_config = self.env.config.copy()
        # TS-GNN/DDQN 智能体：根据局部图观测输出每个候选邻居的 Q 值。
        self.agent = TSGNNRouterAgent(config.agent_config)
        self.config.agent_config = self.agent.config.copy()
        self.config.save_config()
        # 多路径搜索器：评估时基于训练好的 Q 值进行 beam search，得到多个候选路径。
        self.multi_path_router = MultiPathGNNRouter(
            beam_width=self.config.multi_path_beam_width,
            topk_paths=self.config.multi_path_topk_paths,
            max_steps=self.env.max_steps,
        )
        # 静态 FRER 评估用：根据可靠性/风险阈值判断是否复制以及复制几份。
        self.frer_manager = FRERManager(
            reliability_threshold=self.config.frer_reliability_target,
            link_risk_threshold=self.config.frer_link_risk_threshold,
            max_replication_degree=self.config.frer_max_replication_degree,
        )
        # 业务流时隙调度器：把路由时延与等待时延合成，用于第二阶段指标评估。
        self.slot_scheduler = SlotScheduler(
            num_slots=self.config.scheduler_num_slots,
            slot_duration_ms=self.config.scheduler_slot_duration_ms,
        )
        self.writer = SummaryWriter(config.log_dir)
        self.train_step_count = 0
        self.training_stats = {
            'episode_rewards': [],
            'episode_delays': [],
            'episode_hops': [],
            'losses': [],
        }

    @staticmethod
    def _extract_topology_delta(before_stats: dict, after_stats: dict) -> dict:
        """计算一段评估期间新增的拓扑初始化统计。

        环境 reset 时会随机生成拓扑，并统计是否一次就连通、是否经过重试、
        是否触发保底连通机制。这里取评估前后的差值，避免累计历史污染当前评估。
        """
        total_resets = max(int(after_stats['total_resets'] - before_stats['total_resets']), 0)
        total_attempts = max(int(after_stats['total_init_attempts'] - before_stats['total_init_attempts']), 0)
        single_shot = max(int(after_stats['total_single_shot_connected'] - before_stats['total_single_shot_connected']), 0)
        retry_connected = max(int(after_stats['total_retry_connected'] - before_stats['total_retry_connected']), 0)
        fallback = max(int(after_stats['total_fallback_invocations'] - before_stats['total_fallback_invocations']), 0)
        compact_fallback = max(int(after_stats['total_fallback_compact_invocations'] - before_stats['total_fallback_compact_invocations']), 0)

        denom = max(total_resets, 1)
        return {
            'total_resets': total_resets,
            'avg_init_attempts': total_attempts / denom,
            'single_shot_connectivity_rate': single_shot / denom,
            'retry_connected_rate': retry_connected / denom,
            'fallback_rate': fallback / denom,
            'fallback_compact_rate': compact_fallback / denom,
        }

    @staticmethod
    def _format_topology_stats(stats: dict) -> str:
        """把拓扑初始化统计格式化成一行可读日志。"""
        total_resets = float(stats.get('total_resets', 0.0))
        single_shot_rate = stats.get('single_shot_connectivity_rate')
        if single_shot_rate is None:
            single_shot_rate = stats.get('total_single_shot_connected', 0.0) / max(total_resets, 1.0)
        retry_rate = stats.get('retry_connected_rate')
        if retry_rate is None:
            retry_rate = stats.get('total_retry_connected', 0.0) / max(total_resets, 1.0)
        fallback_rate = stats.get('fallback_rate')
        if fallback_rate is None:
            fallback_rate = stats.get('total_fallback_invocations', 0.0) / max(total_resets, 1.0)
        compact_fallback_rate = stats.get('fallback_compact_rate')
        if compact_fallback_rate is None:
            compact_fallback_rate = stats.get('total_fallback_compact_invocations', 0.0) / max(total_resets, 1.0)
        avg_init_attempts = stats.get('avg_init_attempts')
        if avg_init_attempts is None:
            avg_init_attempts = stats.get('total_init_attempts', 0.0) / max(total_resets, 1.0)
        return (
            f"初始化统计| 单次可达率: {single_shot_rate:.2%} | "
            f"平均尝试次数: {avg_init_attempts:.2f} | "
            f"重试连通率: {retry_rate:.2%} | "
            f"保底率: {fallback_rate:.2%} | "
            f"强保底率: {compact_fallback_rate:.2%}"
        )

    def _get_obs(self):
        """从环境中取当前路由决策所需的局部图观测。"""
        return self.env.prepare_decision_observation()

    def train_episode(self):
        """执行一个训练 episode。

        一个 episode 对应一次从 source 到 destination 的逐跳路由尝试。
        每一步模型只选择“下一跳”，环境负责推进路径、计算奖励和判断终止。
        """
        self.env.reset()
        if getattr(self.env, 'require_connected_topology', False) and not self.env._is_connected():
            raise RuntimeError('Initial connected topology generation exhausted; record failure instead of training on it')
        deadlines = getattr(self.config, 'training_deadlines_ms', None)
        if deadlines:
            self.env.deadline = float(np.random.choice(deadlines))
        # 第一阶段仍按单包逐跳训练；Packet 对象让环境记录真实包大小、
        # 路径和状态，同时保持旧版训练接口不变。
        packet = Packet(
            packet_id=f"train-{self.train_step_count + 1}",
            flow_id=self.train_step_count + 1,
            source=self.env.source,
            destination=self.env.destination,
            size_bits=int(self.config.packet_size_bits),
            deadline_ms=float(self.env.deadline),
            priority=1,
        )
        self.env.bind_packet(packet)
        obs = self._get_obs()
        total_reward = 0.0
        losses = []

        while self.env.step_count < self.config.env_config['max_steps']:
            self.train_step_count += 1

            # 当前节点没有候选邻居时，仍交给环境 step 统一产生失败奖励和终止信息。
            if float(np.sum(obs['candidate_mask'])) <= 0:
                _, reward, done, info = self.env.step(0, return_state=False)
                total_reward += reward
                if done:
                    break
                obs = self._get_obs()
                continue

            # 训练阶段使用 epsilon-greedy：早期多探索，后期更多依赖 Q 值。
            action = self.agent.select_action(obs, training=True)
            transition_start_step = self.train_step_count - 1
            _, reward, done, info = self.env.step(action, return_state=False)
            total_reward += reward

            if done:
                next_obs = None
            else:
                next_obs = self._get_obs()
            discounted_reward, discount_steps = reward, 1
            while next_obs is not None and float(np.sum(next_obs['candidate_mask'])) <= 0 and self.env.step_count < self.env.max_steps:
                self.train_step_count += 1
                _, wait_reward, done, info = self.env.step(0, return_state=False)
                total_reward += wait_reward
                discounted_reward += self.agent.config['gamma'] ** discount_steps * wait_reward
                discount_steps += 1
                next_obs = None if done else self._get_obs()

            # 存入经验回放池。next_obs=None 表示终止状态。
            self.agent.store_transition(obs, action, next_obs, discounted_reward, discount_steps)
            interval = self.agent.config['optimize_interval']
            should_optimize = self.train_step_count // interval > transition_start_step // interval
            loss = self.agent.optimize_model() if should_optimize else None
            if loss is not None:
                losses.append(loss)
                if self.agent.config.get('target_update_per_step', False):
                    self.agent.update_target_network()

            obs = next_obs
            if done:
                break

        # 每个 episode 结束后软更新 target network，提高 DDQN 目标值稳定性。
        if not self.agent.config.get('target_update_per_step', False):
            self.agent.update_target_network()
        return {
            'reward': total_reward,
            'delay': info.get('delay', 0.0),
            'hops': info.get('hops', 0.0),
            'reason': info.get('reason', 'unknown'),
            'loss': float(np.mean(losses)) if losses else 0.0,
        }

    def evaluate(self, num_episodes: int = 20, seed_base: int = 100000):
        """Isolated validation; never alters the training environment or RNG."""
        if num_episodes < 1:
            raise ValueError('num_episodes must be positive')
        states = random.getstate(), np.random.get_state(), torch.get_rng_state()
        cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        original_env = self.env
        try:
            self.env = EnhancedRoutingEnv(self.config.env_config)
            return self._evaluate_single_path(num_episodes, seed_base)
        finally:
            self.env = original_env
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)

    def _evaluate_single_path(self, num_episodes: int, seed_base: int):
        """单路径贪心评估。

        与训练不同，这里 training=False，不再做 epsilon 随机探索，
        每一步直接选择当前 Q 值最大的邻居，用来观察第一阶段模型本身的路由能力。
        """
        rewards, delays, hops = [], [], []
        success = 0
        on_time = 0
        topo_stats_before = self.env.get_topology_stats()

        for index in range(num_episodes):
            random.seed(seed_base + index)
            np.random.seed(seed_base + index)
            self.env.reset()
            obs = self._get_obs()
            total_reward = 0.0

            for _ in range(self.config.env_config['max_steps']):
                # 贪心选择下一跳，最终由多次 step 串成一条完整路径。
                action = self.agent.select_action(obs, training=False)
                _, reward, done, info = self.env.step(action, return_state=False)
                total_reward += reward
                if done:
                    break
                obs = self._get_obs()

            rewards.append(total_reward)
            delays.append(info.get('delay', 0.0))
            hops.append(info.get('hops', 0.0))
            if info.get('reason') in ['success', 'timeout_success']:
                success += 1
                if info.get('reason') == 'success':
                    on_time += 1

        topology_stats = self._extract_topology_delta(topo_stats_before, self.env.get_topology_stats())

        return {
            'avg_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'avg_delay': float(np.mean(delays)),
            'std_delay': float(np.std(delays)),
            'avg_hops': float(np.mean(hops)),
            'std_hops': float(np.std(hops)),
            'success_rate': success / num_episodes,
            'on_time_rate': on_time / num_episodes,
            'topology_stats': topology_stats,
        }

    def evaluate_multi_path(self, num_episodes: int = 20):
        """多路径候选评估。

        训练模型仍然只会对“下一跳”打分；MultiPathGNNRouter 在评估时利用这些 Q 值
        做 beam search，保留若干条高分候选路径。它用于观察模型能否支撑备用路径生成。
        """
        rewards, delays, hops = [], [], []
        success = 0
        on_time = 0
        candidate_counts = []
        path_scores = []
        topo_stats_before = self.env.get_topology_stats()

        for _ in range(num_episodes):
            self.env.reset()
            # search_paths 会复制环境状态进行分支搜索，不会改变训练中的原始环境逻辑。
            candidates = self.multi_path_router.search_paths(self.env, self.agent)

            if not candidates:
                rewards.append(-20.0)
                delays.append(0.0)
                hops.append(0.0)
                candidate_counts.append(0)
                path_scores.append(0.0)
                continue

            best = candidates[0]
            reason = best.reason
            rewards.append(float(best.total_reward))
            delays.append(float(best.total_delay))
            hops.append(float(best.hop_count))
            candidate_counts.append(len(candidates))
            path_scores.append(float(best.branch_score))

            if reason in ['success', 'timeout_success']:
                success += 1
                if reason == 'success':
                    on_time += 1

        topology_stats = self._extract_topology_delta(topo_stats_before, self.env.get_topology_stats())

        return {
            'avg_reward': float(np.mean(rewards)),
            'std_reward': float(np.std(rewards)),
            'avg_delay': float(np.mean(delays)),
            'std_delay': float(np.std(delays)),
            'avg_hops': float(np.mean(hops)),
            'std_hops': float(np.std(hops)),
            'success_rate': success / num_episodes,
            'on_time_rate': on_time / num_episodes,
            'avg_candidate_paths': float(np.mean(candidate_counts)) if candidate_counts else 0.0,
            'std_candidate_paths': float(np.std(candidate_counts)) if candidate_counts else 0.0,
            'avg_best_path_score': float(np.mean(path_scores)) if path_scores else 0.0,
            'std_best_path_score': float(np.std(path_scores)) if path_scores else 0.0,
            'topology_stats': topology_stats,
        }

    def evaluate_frer(self, num_episodes: int = 20):
        """静态 FRER + 时隙调度评估。

        这里先为每个 Flow 规划 primary/backup 候选路径，再由 FRERPacketSimulator
        模拟复制传输和目的端消重。它更接近早期“先找出路径集合，再做复制”的方案。
        """
        reliability_values = []
        slot_costs = []
        replicated = 0
        deadline_feasible = 0
        success = 0
        candidate_counts = []
        dsr_values = []
        pdr_values = []
        ru_values = []
        duplicate_elimination_values = []
        route_delay_values = []
        total_delay_values = []
        waiting_delay_values = []
        copy_failure_values = []
        total_flow_count = 0
        topo_stats_before = self.env.get_topology_stats()

        for episode_idx in range(num_episodes):
            self.env.reset()
            # 每个 episode 生成多条业务流，类型/截止时间/带宽等由 flow.py 控制。
            flows = generate_flows(
                num_flows=3,
                num_nodes=self.env.num_nodes,
                source=self.env.source,
                destination=self.env.destination,
                seed=episode_idx,
            )
            total_flow_count += len(flows)
            self.frer_manager.reset_received_packets()

            decisions = []
            route_delays = {}
            queue_delays = {}

            for flow in flows:
                # 静态 FRER：先完整规划候选路径，再根据可靠性估计决定是否复制。
                decision = self.multi_path_router.plan_flow_frer(self.env, self.agent, flow)
                decisions.append(decision)
                candidate_counts.append(float(decision.metadata.get('candidate_count', 0)))
                reliability_values.append(float(decision.reliability_estimate))
                slot_costs.append(float(decision.resource_cost_slots))
                if decision.should_replicate:
                    replicated += 1

                route_delays[flow.flow_id] = float(decision.primary_path.total_delay) if decision.primary_path is not None else float(flow.deadline)
                queue_delays[flow.flow_id] = 0.0

            # 调度器把路由时延、排队时延和时隙等待时延合成为总时延指标。
            scheduled_results, schedule_metrics = self.slot_scheduler.schedule_flows(
                flows,
                route_delays=route_delays,
                queue_delays=queue_delays,
            )

            accepted_packets = 0
            duplicate_packets = 0
            redundant_copy_budget = 0
            for decision in decisions:
                packet_id = f"{episode_idx}-{decision.flow.flow_id}"
                if decision.primary_path is not None:
                    # 包级模拟：复制副本分别沿规划路径传输，目的端只接受第一个到达副本。
                    simulation = FRERPacketSimulator(seed=episode_idx * 1000 + decision.flow.flow_id).simulate_decision(
                        self.env,
                        decision,
                        packet_id=packet_id,
                        enable_random_loss=True,
                    )
                    success += int(simulation.delivered)
                    accepted_packets += simulation.accepted_packets
                    duplicate_packets += simulation.duplicate_packets
                    redundant_copy_budget += simulation.redundant_copy_budget
                    copy_failure_values.append(simulation.copy_failure_rate)

            deadline_feasible += sum(int(item.feasible) for item in scheduled_results)
            dsr_values.append(schedule_metrics['deadline_satisfaction_ratio'])
            pdr_values.append(accepted_packets / max(len(flows), 1))
            ru_values.append(schedule_metrics['resource_utilization'])
            duplicate_elimination_values.append(
                duplicate_packets / max(redundant_copy_budget, 1)
            )
            route_delay_values.append(float(np.mean([item.route_delay for item in scheduled_results])) if scheduled_results else 0.0)
            total_delay_values.append(float(np.mean([item.total_delay for item in scheduled_results])) if scheduled_results else 0.0)
            waiting_delay_values.append(schedule_metrics['avg_waiting_delay'])

        topology_stats = self._extract_topology_delta(topo_stats_before, self.env.get_topology_stats())

        return {
            'avg_reliability': float(np.mean(reliability_values)) if reliability_values else 0.0,
            'std_reliability': float(np.std(reliability_values)) if reliability_values else 0.0,
            'avg_slot_cost': float(np.mean(slot_costs)) if slot_costs else 0.0,
            'std_slot_cost': float(np.std(slot_costs)) if slot_costs else 0.0,
            'replication_rate': replicated / max(total_flow_count, 1),
            'deadline_feasible_rate': deadline_feasible / max(total_flow_count, 1),
            'success_rate': success / max(total_flow_count, 1),
            'avg_candidate_paths': float(np.mean(candidate_counts)) if candidate_counts else 0.0,
            'deadline_satisfaction_ratio': float(np.mean(dsr_values)) if dsr_values else 0.0,
            'packet_delivery_ratio': float(np.mean(pdr_values)) if pdr_values else 0.0,
            'resource_utilization': float(np.mean(ru_values)) if ru_values else 0.0,
            'duplicate_elimination_rate': float(np.mean(duplicate_elimination_values)) if duplicate_elimination_values else 0.0,
            'copy_failure_rate': float(np.mean(copy_failure_values)) if copy_failure_values else 0.0,
            'copy_loss_rate': float(np.mean(copy_failure_values)) if copy_failure_values else 0.0,
            'avg_route_delay': float(np.mean(route_delay_values)) if route_delay_values else 0.0,
            'avg_total_delay': float(np.mean(total_delay_values)) if total_delay_values else 0.0,
            'avg_waiting_delay': float(np.mean(waiting_delay_values)) if waiting_delay_values else 0.0,
            'topology_stats': topology_stats,
        }

    def evaluate_local_frer(self, num_episodes: int = 20):
        """局部风险感知 FRER 评估。

        当前更推荐看的第二阶段评估接口：数据包先沿主路径逐跳推进，
        当某一跳链路风险超过阈值时，在当前节点触发复制；
        主副本继续走主路径，备用副本从复制点开始用训练好的模型寻找另一条后续路径，
        最后在目的端进行重复包消除。
        """
        reliability_values = []
        slot_costs = []
        replicated = 0
        deadline_feasible = 0
        success = 0
        dsr_values = []
        pdr_values = []
        ru_values = []
        duplicate_elimination_values = []
        route_delay_values = []
        total_delay_values = []
        waiting_delay_values = []
        copy_failure_values = []
        trigger_values = []
        total_flow_count = 0
        topo_stats_before = self.env.get_topology_stats()

        for episode_idx in range(num_episodes):
            self.env.reset()
            # 同一个 episode 内的多条 flow 共用同一张拓扑，便于公平比较不同业务流。
            episode_snapshot = self.env.get_snapshot()
            flows = generate_flows(
                num_flows=3,
                num_nodes=self.env.num_nodes,
                source=self.env.source,
                destination=self.env.destination,
                seed=episode_idx,
            )
            total_flow_count += len(flows)

            accepted_packets = 0
            duplicate_packets = 0
            redundant_copy_budget = 0
            route_delays = {}
            queue_delays = {}
            episode_deadline_hits = 0

            for flow in flows:
                # 每条 flow 都从相同拓扑快照开始，避免上一条流的路由过程污染当前流。
                self.env.load_snapshot(episode_snapshot)
                decision, simulation, _ = simulate_local_frer(
                    self.env,
                    self.agent,
                    flow,
                    seed=episode_idx * 1000 + flow.flow_id,
                    enable_random_loss=True,
                    risk_threshold=self.config.frer_link_risk_threshold,
                    loop_policy="soft",
                )

                reliability_values.append(float(decision.reliability_estimate))
                slot_costs.append(float(decision.resource_cost_slots))
                trigger_values.append(float(bool(decision.metadata.get('replication_triggered', False))))
                if decision.should_replicate:
                    replicated += 1

                success += int(simulation.delivered)
                accepted_packets += simulation.accepted_packets
                duplicate_packets += simulation.duplicate_packets
                redundant_copy_budget += simulation.redundant_copy_budget
                copy_failure_values.append(simulation.copy_failure_rate)

                # route_delay 来自路径传播/链路时延；total_delay 优先采用包级模拟中的首达时间。
                route_delay = float(decision.primary_path.total_delay) if decision.primary_path is not None else float(flow.deadline)
                total_delay = float(simulation.first_arrival_time_ms) if simulation.first_arrival_time_ms is not None else float(flow.deadline)
                route_delays[flow.flow_id] = route_delay
                queue_delays[flow.flow_id] = 0.0
                route_delay_values.append(route_delay)
                total_delay_values.append(total_delay)
                if simulation.events:
                    waiting_delay_values.append(float(np.mean([event.slot_finish_ms for event in simulation.events])))
                else:
                    waiting_delay_values.append(0.0)

                on_time = bool(simulation.delivered and simulation.first_arrival_time_ms is not None
                               and simulation.first_arrival_time_ms <= float(flow.deadline))
                episode_deadline_hits += int(on_time)
                deadline_feasible += int(on_time)

            # 这里的调度结果用于统计资源利用率和 deadline satisfaction ratio。
            _, schedule_metrics = self.slot_scheduler.schedule_flows(
                flows,
                route_delays=route_delays,
                queue_delays=queue_delays,
            )
            dsr_values.append(episode_deadline_hits / max(len(flows), 1))
            pdr_values.append(accepted_packets / max(len(flows), 1))
            ru_values.append(schedule_metrics['resource_utilization'])
            duplicate_elimination_values.append(
                duplicate_packets / max(redundant_copy_budget, 1)
            )

        topology_stats = self._extract_topology_delta(topo_stats_before, self.env.get_topology_stats())

        return {
            'avg_reliability': float(np.mean(reliability_values)) if reliability_values else 0.0,
            'std_reliability': float(np.std(reliability_values)) if reliability_values else 0.0,
            'avg_slot_cost': float(np.mean(slot_costs)) if slot_costs else 0.0,
            'std_slot_cost': float(np.std(slot_costs)) if slot_costs else 0.0,
            'replication_rate': replicated / max(total_flow_count, 1),
            'trigger_rate': float(np.mean(trigger_values)) if trigger_values else 0.0,
            'deadline_feasible_rate': deadline_feasible / max(total_flow_count, 1),
            'success_rate': success / max(total_flow_count, 1),
            'avg_candidate_paths': 0.0,
            'deadline_satisfaction_ratio': float(np.mean(dsr_values)) if dsr_values else 0.0,
            'packet_delivery_ratio': float(np.mean(pdr_values)) if pdr_values else 0.0,
            'resource_utilization': float(np.mean(ru_values)) if ru_values else 0.0,
            'duplicate_elimination_rate': float(np.mean(duplicate_elimination_values)) if duplicate_elimination_values else 0.0,
            'copy_failure_rate': float(np.mean(copy_failure_values)) if copy_failure_values else 0.0,
            'copy_loss_rate': float(np.mean(copy_failure_values)) if copy_failure_values else 0.0,
            'avg_route_delay': float(np.mean(route_delay_values)) if route_delay_values else 0.0,
            'avg_total_delay': float(np.mean(total_delay_values)) if total_delay_values else 0.0,
            'avg_waiting_delay': float(np.mean(waiting_delay_values)) if waiting_delay_values else 0.0,
            'topology_stats': topology_stats,
        }

    def evaluate_packet_stream(self, packet_count: int = 20, seed: int = 0):
        """Evaluate consecutive packets on one evolving network.

        This is a first-stage routing evaluation only: no FRER replication,
        duplicate elimination or scheduling is involved.  The first packet
        initializes the topology; subsequent packets reuse the environment
        clock, node positions and queues and therefore observe a changing
        network.
        """
        self.env.reset()
        flows = generate_flows(
            1,
            num_nodes=self.env.num_nodes,
            source=self.env.source,
            destination=self.env.destination,
            seed=seed,
        )
        simulator = PacketRouteSimulator(self.env, self.agent, max_steps=self.env.max_steps)
        results = simulator.run_flow(flows[0], packet_count, training=False)
        if not results:
            return {
                'packet_count': 0,
                'success_rate': 0.0,
                'on_time_rate': 0.0,
                'avg_delay': 0.0,
                'avg_hops': 0.0,
                'start_time_ms': 0.0,
                'end_time_ms': float(self.env.simulation_time_ms),
                'results': [],
            }

        return {
            'packet_count': len(results),
            'success_rate': float(np.mean([item.success for item in results])),
            'on_time_rate': float(np.mean([item.on_time for item in results])),
            'avg_delay': float(np.mean([item.total_delay_ms for item in results])),
            'avg_hops': float(np.mean([item.hop_count for item in results])),
            'start_time_ms': float(results[0].packet.creation_time_ms),
            'end_time_ms': float(self.env.simulation_time_ms),
            'results': [item.to_dict() for item in results],
        }

    def evaluate_multi_flow_packet_stream(self, flow_count: int = 3,
                                          packets_per_flow: int = 10,
                                          seed: int = 0):
        """Evaluate inter-flow packet routing on one evolving topology.

        This remains a routing-only experiment.  Flows are served
        sequentially so their packets share the changing topology and queue
        state, while FRER and slot scheduling are intentionally absent.
        """
        self.env.reset()
        flows = generate_flows(
            flow_count,
            num_nodes=self.env.num_nodes,
            source=self.env.source,
            destination=self.env.destination,
            seed=seed,
        )
        simulator = PacketRouteSimulator(self.env, self.agent, max_steps=self.env.max_steps)
        results = simulator.run_flows(flows, packets_per_flow, training=False)
        summary = simulator.summarize(results)
        summary.update({
            'flow_count': int(flow_count),
            'packets_per_flow': int(packets_per_flow),
            'end_time_ms': float(self.env.simulation_time_ms),
            'results': [item.to_dict() for item in results],
        })
        return summary

    @staticmethod
    def _compute_selection_score(eval_info: dict) -> float:
        """综合评分：成功率优先，同时约束时延、跳数和波动。"""
        success_term = 140.0 * eval_info['success_rate']
        on_time_term = 60.0 * eval_info['on_time_rate']
        delay_term = 0.18 * eval_info['avg_delay']
        hops_term = 2.5 * eval_info['avg_hops']
        stability_term = 0.03 * eval_info['std_reward'] + 0.05 * eval_info['std_delay']
        return float(success_term + on_time_term - delay_term - hops_term - stability_term)

    def train(self):
        """完整训练入口。

        周期性执行：
            - train_episode：更新第一阶段 TS-GNN/DDQN 路由模型；
            - evaluate：单路径贪心评估；
            - evaluate_multi_path：候选路径评估；
            - evaluate_local_frer：当前主线的局部动态 FRER 评估；
            - evaluate_frer：旧版静态 FRER 对比评估，默认关闭。
        best_model 根据选择评分保存，final_model 始终保存最后一轮参数。
        """
        print(f"开始训练: {self.config.exp_name}")
        print(f"设备: {self.agent.device}")
        print(f"graph_max_nodes: {self.config.env_config['graph_max_nodes']}")
        print(
            f"评估模式: {'单路径+多路径' if self.config.enable_multi_path_eval else '仅单路径'} | "
            f"Beam={self.config.multi_path_beam_width} TopK={self.config.multi_path_topk_paths}"
        )
        print('-' * 60)

        best_selection_score = (-float('inf'),) * 4
        for episode in range(self.config.num_episodes):
            # 训练一步完整 source->destination 路由尝试，并记录奖励、时延、跳数和 loss。
            train_info = self.train_episode()
            self.training_stats['episode_rewards'].append(train_info['reward'])
            self.training_stats['episode_delays'].append(train_info['delay'])
            self.training_stats['episode_hops'].append(train_info['hops'])
            self.training_stats['losses'].append(train_info['loss'])

            self.writer.add_scalar('Train/Reward', train_info['reward'], episode)
            self.writer.add_scalar('Train/Delay', train_info['delay'], episode)
            self.writer.add_scalar('Train/Hops', train_info['hops'], episode)
            self.writer.add_scalar('Train/Loss', train_info['loss'], episode)

            if episode % self.config.eval_interval == 0 and episode > 0:
                # SP 是第一阶段最直接的能力指标：只看单路径贪心路由是否成功。
                eval_sp = self.evaluate(num_episodes=self.config.eval_episodes)
                selection_target = eval_sp
                selection_tag = 'SP'

                self.writer.add_scalar('EvalSP/AvgReward', eval_sp['avg_reward'], episode)
                self.writer.add_scalar('EvalSP/StdReward', eval_sp['std_reward'], episode)
                self.writer.add_scalar('EvalSP/SuccessRate', eval_sp['success_rate'], episode)
                self.writer.add_scalar('EvalSP/OnTimeRate', eval_sp['on_time_rate'], episode)
                self.writer.add_scalar('EvalSP/AvgDelay', eval_sp['avg_delay'], episode)
                self.writer.add_scalar('EvalSP/StdDelay', eval_sp['std_delay'], episode)
                self.writer.add_scalar('EvalSP/AvgHops', eval_sp['avg_hops'], episode)
                self.writer.add_scalar('EvalSP/AvgInitAttempts', eval_sp['topology_stats']['avg_init_attempts'], episode)
                self.writer.add_scalar('EvalSP/SingleShotConnectivityRate', eval_sp['topology_stats']['single_shot_connectivity_rate'], episode)

                print(
                    f"Episode {episode} | [SP] Reward: {eval_sp['avg_reward']:.2f} | 成功率: {eval_sp['success_rate']:.2%} | "
                    f"按时率: {eval_sp['on_time_rate']:.2%} | 平均延迟: {eval_sp['avg_delay']:.2f}ms | "
                    f"平均跳数: {eval_sp['avg_hops']:.2f}"
                )
                print(self._format_topology_stats(eval_sp['topology_stats']))

                if self.config.enable_multi_path_eval:
                    # MP 用同一个 TS-GNN 模型扩展多条候选路径，用于备用路径能力观察。
                    eval_mp = self.evaluate_multi_path(num_episodes=self.config.eval_episodes)
                    self.writer.add_scalar('EvalMP/AvgReward', eval_mp['avg_reward'], episode)
                    self.writer.add_scalar('EvalMP/StdReward', eval_mp['std_reward'], episode)
                    self.writer.add_scalar('EvalMP/SuccessRate', eval_mp['success_rate'], episode)
                    self.writer.add_scalar('EvalMP/OnTimeRate', eval_mp['on_time_rate'], episode)
                    self.writer.add_scalar('EvalMP/AvgDelay', eval_mp['avg_delay'], episode)
                    self.writer.add_scalar('EvalMP/StdDelay', eval_mp['std_delay'], episode)
                    self.writer.add_scalar('EvalMP/AvgHops', eval_mp['avg_hops'], episode)
                    self.writer.add_scalar('EvalMP/AvgCandidatePaths', eval_mp['avg_candidate_paths'], episode)
                    self.writer.add_scalar('EvalMP/AvgBestPathScore', eval_mp['avg_best_path_score'], episode)
                    self.writer.add_scalar('EvalMP/AvgInitAttempts', eval_mp['topology_stats']['avg_init_attempts'], episode)
                    self.writer.add_scalar('EvalMP/SingleShotConnectivityRate', eval_mp['topology_stats']['single_shot_connectivity_rate'], episode)

                    print(
                        f"Episode {episode} | [MP] Reward: {eval_mp['avg_reward']:.2f} | 成功率: {eval_mp['success_rate']:.2%} | "
                        f"按时率: {eval_mp['on_time_rate']:.2%} | 平均延迟: {eval_mp['avg_delay']:.2f}ms | "
                        f"平均跳数: {eval_mp['avg_hops']:.2f} | 候选路径: {eval_mp['avg_candidate_paths']:.2f}"
                    )
                    print(self._format_topology_stats(eval_mp['topology_stats']))

                    if self.config.use_multi_path_score_for_selection:
                        selection_target = eval_mp
                        selection_tag = 'MP'

                if self.config.enable_frer_eval and self.config.enable_static_frer_eval:
                    # StaticFRER 是旧版“先规划完整主/备路径，再复制传输”的评估。
                    # 默认关闭，避免学习主线被静态路径逻辑干扰。
                    eval_frer = self.evaluate_frer(num_episodes=self.config.eval_episodes)
                    self.writer.add_scalar('EvalStaticFRER/AvgReliability', eval_frer['avg_reliability'], episode)
                    self.writer.add_scalar('EvalStaticFRER/StdReliability', eval_frer['std_reliability'], episode)
                    self.writer.add_scalar('EvalStaticFRER/AvgSlotCost', eval_frer['avg_slot_cost'], episode)
                    self.writer.add_scalar('EvalStaticFRER/StdSlotCost', eval_frer['std_slot_cost'], episode)
                    self.writer.add_scalar('EvalStaticFRER/ReplicationRate', eval_frer['replication_rate'], episode)
                    self.writer.add_scalar('EvalStaticFRER/DeadlineFeasibleRate', eval_frer['deadline_feasible_rate'], episode)
                    self.writer.add_scalar('EvalStaticFRER/SuccessRate', eval_frer['success_rate'], episode)
                    self.writer.add_scalar('EvalStaticFRER/DeadlineSatisfactionRatio', eval_frer['deadline_satisfaction_ratio'], episode)
                    self.writer.add_scalar('EvalStaticFRER/PacketDeliveryRatio', eval_frer['packet_delivery_ratio'], episode)
                    self.writer.add_scalar('EvalStaticFRER/ResourceUtilization', eval_frer['resource_utilization'], episode)
                    self.writer.add_scalar('EvalStaticFRER/DuplicateEliminationRate', eval_frer['duplicate_elimination_rate'], episode)
                    self.writer.add_scalar('EvalStaticFRER/CopyFailureRate', eval_frer['copy_failure_rate'], episode)
                    self.writer.add_scalar('EvalStaticFRER/AvgRouteDelay', eval_frer['avg_route_delay'], episode)
                    self.writer.add_scalar('EvalStaticFRER/AvgTotalDelay', eval_frer['avg_total_delay'], episode)
                    self.writer.add_scalar('EvalStaticFRER/AvgWaitingDelay', eval_frer['avg_waiting_delay'], episode)

                    print(
                        f"Episode {episode} | [StaticFRER] Reliability: {eval_frer['avg_reliability']:.4f} | "
                        f"Replication: {eval_frer['replication_rate']:.2%} | DSR: {eval_frer['deadline_satisfaction_ratio']:.2%} | "
                        f"PDR: {eval_frer['packet_delivery_ratio']:.2%} | RU: {eval_frer['resource_utilization']:.2%}"
                    )

                if self.config.enable_frer_eval and self.config.enable_local_frer_eval:
                    # LocalFRER 是当前主线：路径和复制点都由训练好的模型动态逐跳推理。
                    eval_local_frer = self.evaluate_local_frer(num_episodes=self.config.eval_episodes)
                    self.writer.add_scalar('EvalLocalFRER/AvgReliability', eval_local_frer['avg_reliability'], episode)
                    self.writer.add_scalar('EvalLocalFRER/StdReliability', eval_local_frer['std_reliability'], episode)
                    self.writer.add_scalar('EvalLocalFRER/AvgSlotCost', eval_local_frer['avg_slot_cost'], episode)
                    self.writer.add_scalar('EvalLocalFRER/StdSlotCost', eval_local_frer['std_slot_cost'], episode)
                    self.writer.add_scalar('EvalLocalFRER/ReplicationRate', eval_local_frer['replication_rate'], episode)
                    self.writer.add_scalar('EvalLocalFRER/TriggerRate', eval_local_frer['trigger_rate'], episode)
                    self.writer.add_scalar('EvalLocalFRER/DeadlineFeasibleRate', eval_local_frer['deadline_feasible_rate'], episode)
                    self.writer.add_scalar('EvalLocalFRER/SuccessRate', eval_local_frer['success_rate'], episode)
                    self.writer.add_scalar('EvalLocalFRER/DeadlineSatisfactionRatio', eval_local_frer['deadline_satisfaction_ratio'], episode)
                    self.writer.add_scalar('EvalLocalFRER/PacketDeliveryRatio', eval_local_frer['packet_delivery_ratio'], episode)
                    self.writer.add_scalar('EvalLocalFRER/ResourceUtilization', eval_local_frer['resource_utilization'], episode)
                    self.writer.add_scalar('EvalLocalFRER/DuplicateEliminationRate', eval_local_frer['duplicate_elimination_rate'], episode)
                    self.writer.add_scalar('EvalLocalFRER/CopyFailureRate', eval_local_frer['copy_failure_rate'], episode)
                    self.writer.add_scalar('EvalLocalFRER/AvgRouteDelay', eval_local_frer['avg_route_delay'], episode)
                    self.writer.add_scalar('EvalLocalFRER/AvgTotalDelay', eval_local_frer['avg_total_delay'], episode)
                    self.writer.add_scalar('EvalLocalFRER/AvgWaitingDelay', eval_local_frer['avg_waiting_delay'], episode)

                    print(
                        f"Episode {episode} | [LocalFRER] Trigger: {eval_local_frer['trigger_rate']:.2%} | "
                        f"Replication: {eval_local_frer['replication_rate']:.2%} | DSR: {eval_local_frer['deadline_satisfaction_ratio']:.2%} | "
                        f"PDR: {eval_local_frer['packet_delivery_ratio']:.2%} | CopyFailure: {eval_local_frer['copy_failure_rate']:.2%}"
                    )

                selection_score = selection_key(selection_target)
                self.writer.add_scalar('Eval/OnTimeSelection', selection_score[0], episode)

                print(f"Episode {episode} | 选模依据: {selection_tag} | 时限优先: {selection_score}")

                if selection_score > best_selection_score:
                    # best_model 代表某个评估点的最优综合评分；可能受随机评估波动影响。
                    best_selection_score = selection_score
                    self.agent.save(os.path.join(self.config.checkpoint_dir, 'best_model.pth'))

            if episode % self.config.save_interval == 0 and episode > 0:
                # 定期保存中间 checkpoint，便于回滚或做训练过程对比。
                self.agent.save(os.path.join(self.config.checkpoint_dir, f'episode_{episode}.pth'))

            if episode % self.config.log_interval == 0:
                recent_rewards = self.training_stats['episode_rewards'][-10:]
                print(
                    f"Episode {episode} | 最近10局平均奖励: {np.mean(recent_rewards):.2f} | "
                    f"Loss: {train_info['loss']:.4f}"
                )

        # final_model 是训练最后一轮的模型，适合作为后续 demo/批量评估的默认模型。
        self.agent.save(os.path.join(self.config.checkpoint_dir, 'final_model.pth'))
        np.save(os.path.join(self.config.save_dir, 'training_stats.npy'), self.training_stats)
        self.plot_training_curves()
        print(f"训练完成! 最佳时限优先指标: {best_selection_score}")
        print(self._format_topology_stats(self.env.get_topology_stats()))

    def plot_training_curves(self):
        """保存训练曲线图：奖励、时延、跳数和 loss。"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes[0, 0].plot(self.training_stats['episode_rewards'])
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 1].plot(self.training_stats['episode_delays'])
        axes[0, 1].set_title('Episode Delays')
        axes[1, 0].plot(self.training_stats['episode_hops'])
        axes[1, 0].set_title('Episode Hops')
        axes[1, 1].plot(self.training_stats['losses'])
        axes[1, 1].set_title('Training Loss')
        plt.tight_layout()
        plt.savefig(os.path.join(self.config.save_dir, 'training_curves.png'), dpi=300)


if __name__ == '__main__':
    # 直接运行本文件时，按默认配置启动一次完整训练。
    config = GNNTrainingConfig()
    trainer = GNNTrainer(config)
    trainer.train()
