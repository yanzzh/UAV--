"""
================================================================================
文件名: baseline_routing.py
文件作用: 实现多种经典路由算法作为基准对比
================================================================================

【核心功能】
1. 随机路由 (Random Routing)
2. 贪心算法 (Greedy Routing) - 每跳选择距离目标最近的邻居
3. 最少跳数 (Shortest Hop Routing) - 使用Dijkstra算法
4. 能量感知路由 (Energy-Aware Routing) - 考虑节点能量
5. AODV启发式 (AODV-like Heuristic) - 按跳数+延迟启发式选择

【调用方式】
env = EnhancedRoutingEnv(config)
agent = BaselineRoutingAgent(agent_type='greedy', env=env)
action = agent.select_action(state, mask)
"""

import numpy as np
import heapq
from typing import Dict, List, Tuple, Optional
from enum import Enum


class BaselineType(Enum):
    """基准算法类型"""
    RANDOM = "random"           # 随机路由
    GREEDY = "greedy"           # 贪心（按距离）
    SHORTEST_HOP = "shortest_hop"  # 最少跳数（Dijkstra）
    ENERGY_AWARE = "energy_aware"   # 能量感知
    AODV_LIKE = "aodv_like"     # AODV启发式


class BaselineRoutingAgent:
    """
    基准路由智能体 - 实现多种经典路由算法
    提供与DQN智能体相同的接口 (select_action)
    """
    
    def __init__(self, agent_type: str, env):
        """
        初始化基准智能体
        
        Args:
            agent_type: str - 算法类型 ('random', 'greedy', 'shortest_hop', 'energy_aware', 'aodv_like')
            env: EnhancedRoutingEnv - 环境实例
        """
        self.agent_type = agent_type
        self.env = env
        self.node_energy = {}  # 节点能量表（用于能量感知路由）
        self._reset_energy()
        
    def _reset_energy(self):
        """初始化节点能量"""
        for node_id in range(self.env.num_nodes):
            self.node_energy[node_id] = 100.0  # 初始能量100%
    
    def select_action(self, state, mask, training=False):
        """
        选择路由动作
        
        Args:
            state: np.ndarray 或 None - 状态向量（基准算法不使用）
            mask: np.ndarray - 动作掩码 (0=不可用, 1=可用)
            training: bool - 是否训练模式（基准算法不用）
            
        Returns:
            int - 选择的动作（邻接节点下标）
        """
        # 获取可用邻接节点列表
        available_actions = np.where(mask)[0].tolist()
        
        if not available_actions:
            # 若无可用邻居，随机选择（不应该出现）
            return np.random.randint(0, len(mask))
        
        # 根据算法类型选择动作
        if self.agent_type == BaselineType.RANDOM.value:
            return self._select_random(available_actions)
        
        elif self.agent_type == BaselineType.GREEDY.value:
            return self._select_greedy(available_actions, state)
        
        elif self.agent_type == BaselineType.SHORTEST_HOP.value:
            return self._select_shortest_hop(available_actions, state)
        
        elif self.agent_type == BaselineType.ENERGY_AWARE.value:
            return self._select_energy_aware(available_actions, state)
        
        elif self.agent_type == BaselineType.AODV_LIKE.value:
            return self._select_aodv_like(available_actions, state)
        
        else:
            return available_actions[0]
    
    def _select_random(self, available_actions: List[int]) -> int:
        """
        随机路由 - 从可用邻接中随机选择
        
        Args:
            available_actions: List[int] - 可用邻接下标列表
            
        Returns:
            int - 选中的动作下标
        """
        return np.random.choice(available_actions)
    
    def _select_greedy(self, available_actions: List[int], state: np.ndarray) -> int:
        """
        贪心路由 - 选择距离目标最近的邻接
        
        原理: 每跳选择当前最接近目标的邻居（欧氏距离）
        优点: 简单快速
        缺点: 可能陷入局部最优或死胡同
        
        Args:
            available_actions: List[int] - 可用邻接下标列表
            state: np.ndarray - 状态向量
            
        Returns:
            int - 选中的动作下标
        """
        current_node = self.env.current_node
        dest_node = self.env.destination
        
        # 获取当前节点和目标节点位置
        current_pos = self.env.node_positions[current_node]
        dest_pos = self.env.node_positions[dest_node]
        
        # 对每个可用邻接计算到目标的距离
        min_distance = float('inf')
        best_action = available_actions[0]
        
        # 获取邻居列表
        neighbors_list = self.env._get_neighbors()
        neighbors_dict = {i: neighbor_id for i, (neighbor_id, _) in enumerate(neighbors_list)}
        
        for action in available_actions:
            if action < len(neighbors_list):
                neighbor_node = neighbors_dict.get(action, neighbors_list[0][0])
                neighbor_pos = self.env.node_positions[neighbor_node]
                
                # 计算邻接到目标的欧氏距离
                distance = np.linalg.norm(neighbor_pos - dest_pos)
                
                if distance < min_distance:
                    min_distance = distance
                    best_action = action
        
        return best_action
    
    def _select_shortest_hop(self, available_actions: List[int], state: np.ndarray) -> int:
        """
        最少跳数路由 - 使用Dijkstra算法计算全局最优路径
        
        原理: 维护一个有向图，每次从当前节点使用Dijkstra算法
              找到到目标节点最少跳数的邻接
        优点: 全局最优（在链路稳定时）
        缺点: 计算复杂度高，需要维护图结构
        
        Args:
            available_actions: List[int] - 可用邻接下标列表
            state: np.ndarray - 状态向量
            
        Returns:
            int - 选中的动作下标
        """
        current_node = self.env.current_node
        dest_node = self.env.destination
        
        # 构建图：如果两节点距离 <= comm_range，则相连
        graph = {i: [] for i in range(self.env.num_nodes)}
        for i in range(self.env.num_nodes):
            pos_i = self.env.node_positions[i]
            for j in range(i + 1, self.env.num_nodes):
                pos_j = self.env.node_positions[j]
                distance = np.linalg.norm(pos_i - pos_j)
                if distance <= self.env.comm_range:
                    graph[i].append(j)
                    graph[j].append(i)
        
        # 使用Dijkstra算法找最短路径
        distances = {i: float('inf') for i in range(self.env.num_nodes)}
        distances[current_node] = 0
        parent = {i: None for i in range(self.env.num_nodes)}
        pq = [(0, current_node)]
        
        while pq:
            curr_dist, curr_node_id = heapq.heappop(pq)
            
            if curr_dist > distances[curr_node_id]:
                continue
            
            for neighbor_id in graph[curr_node_id]:
                new_dist = curr_dist + 1
                if new_dist < distances[neighbor_id]:
                    distances[neighbor_id] = new_dist
                    parent[neighbor_id] = curr_node_id
                    heapq.heappush(pq, (new_dist, neighbor_id))
        
        # 从最短路径中找下一跳
        if parent[dest_node] is None and dest_node != current_node:
            # 无路径到达目标，选择第一个可用邻接
            return available_actions[0]
        
        # 反向追踪找当前节点的下一跳
        next_node = dest_node
        while parent[next_node] is not None and parent[next_node] != current_node:
            next_node = parent[next_node]
        
        # 在available_actions中找对应next_node的action
        neighbors_list = self.env._get_neighbors()
        for action_idx, (neighbor_node, _) in enumerate(neighbors_list):
            if neighbor_node == next_node and action_idx in available_actions:
                return action_idx
        
        return available_actions[0]
    
    def _select_energy_aware(self, available_actions: List[int], state: np.ndarray) -> int:
        """
        能量感知路由 - 选择能量充足的邻接
        
        原理: 优先选择剩余能量最多的邻接，避免耗尽某些节点
        优点: 平衡网络能量消耗，延长网络寿命
        缺点: 可能不是最短路径
        
        Args:
            available_actions: List[int] - 可用邻接下标列表
            state: np.ndarray - 状态向量
            
        Returns:
            int - 选中的动作下标
        """
        current_node = self.env.current_node
        dest_node = self.env.destination
        
        best_action = available_actions[0]
        best_score = -float('inf')
        
        neighbors_list = self.env._get_neighbors()
        
        for action in available_actions:
            if action < len(neighbors_list):
                neighbor_node = neighbors_list[action][0]
                neighbor_energy = self.node_energy.get(neighbor_node, 100.0)
                
                # 计算综合评分：能量 + 向目标靠近的方向奖励
                neighbor_pos = self.env.node_positions[neighbor_node]
                dest_pos = self.env.node_positions[dest_node]
                current_pos = self.env.node_positions[current_node]
                
                # 距离改进：当前到目标距离 - 邻接到目标距离
                dist_improvement = (np.linalg.norm(current_pos - dest_pos) - 
                                   np.linalg.norm(neighbor_pos - dest_pos))
                
                # 综合评分：能量权重60% + 方向权重40%
                score = neighbor_energy * 0.6 + dist_improvement * 0.4
                
                if score > best_score:
                    best_score = score
                    best_action = action
        
        # 每次跳转时扣除邻接的能量
        if best_action < len(neighbors_list):
            neighbor_node = neighbors_list[best_action][0]
            self.node_energy[neighbor_node] = max(0, self.node_energy[neighbor_node] - 1.0)
        
        return best_action
    
    def _select_aodv_like(self, available_actions: List[int], state: np.ndarray) -> int:
        """
        AODV启发式路由 - 结合跳数和延迟的启发式选择
        
        原理: AODV是按需距离矢量协议，这里模拟其启发式：
              优先选择离目标最近且跳数少的邻接
        优点: 平衡延迟和路径长度
        缺点: 启发式不总是最优
        
        Args:
            available_actions: List[int] - 可用邻接下标列表
            state: np.ndarray - 状态向量
            
        Returns:
            int - 选中的动作下标
        """
        current_node = self.env.current_node
        dest_node = self.env.destination
        
        # 获取当前->目标距离（基准）
        current_pos = self.env.node_positions[current_node]
        dest_pos = self.env.node_positions[dest_node]
        current_dist_to_dest = np.linalg.norm(current_pos - dest_pos)
        
        best_action = available_actions[0]
        best_score = -float('inf')
        
        neighbors_list = self.env._get_neighbors()
        
        for action in available_actions:
            if action < len(neighbors_list):
                neighbor_node = neighbors_list[action][0]
                neighbor_pos = self.env.node_positions[neighbor_node]
                
                # 计算邻接到目标的距离改进（越大越好）
                neighbor_dist_to_dest = np.linalg.norm(neighbor_pos - dest_pos)
                if current_dist_to_dest > 0:
                    dist_improvement = (current_dist_to_dest - neighbor_dist_to_dest) / current_dist_to_dest
                else:
                    dist_improvement = 0
                
                # 获取该邻接的链路质量
                link_quality = neighbors_list[action][1]
                link_score = link_quality.get_score() if link_quality else 0.5
                
                # 综合评分：距离改进 70% + 链路质量 30%
                score = dist_improvement * 0.7 + link_score * 0.3
                
                if score > best_score:
                    best_score = score
                    best_action = action
        
        return best_action
    
    def reset(self):
        """重置智能体状态（如能量表）"""
        self._reset_energy()


# ================================================================================
# 【辅助函数】批量评估基准算法
# ================================================================================

def evaluate_baselines(env, num_episodes=100, baseline_types=None):
    """
    批量评估多种基准算法
    
    Args:
        env: EnhancedRoutingEnv - 环境实例
        num_episodes: int - 每种算法的评估轮数
        baseline_types: List[str] - 要评估的算法列表，如果为None则评估所有
        
    Returns:
        dict - 各算法的评估结果
    """
    import torch
    
    if baseline_types is None:
        baseline_types = [BaselineType.RANDOM.value,
                         BaselineType.GREEDY.value,
                         BaselineType.SHORTEST_HOP.value,
                         BaselineType.ENERGY_AWARE.value,
                         BaselineType.AODV_LIKE.value]
    
    results = {}
    
    for baseline_type in baseline_types:
        print(f"\n评估基准算法: {baseline_type.upper()}")
        
        agent = BaselineRoutingAgent(baseline_type, env)
        
        # 评估
        episode_rewards = []
        episode_delays = []
        episode_hops = []
        success_count = 0
        
        for episode in range(num_episodes):
            state = env.reset()
            done = False
            total_reward = 0
            path = [env.current_node]
            
            for step in range(env.max_steps):
                mask = env.get_action_mask()
                action = agent.select_action(state, mask, training=False)
                
                next_state, reward, done, info = env.step(action)
                total_reward += reward
                path.append(env.current_node)
                
                if done:
                    break
                
                state = next_state
            
            episode_rewards.append(total_reward)
            episode_delays.append(info.get('delay', 0))
            episode_hops.append(info.get('hops', 0))
            
            if info.get('reason') in ['success', 'timeout_success']:
                success_count += 1
            
            if (episode + 1) % 20 == 0:
                print(f"  进度: {episode + 1}/{num_episodes} | "
                      f"成功率: {success_count/(episode+1):.2%}")
            
            agent.reset()
        
        results[baseline_type] = {
            'success_rate': success_count / num_episodes,
            'avg_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'avg_delay': np.mean(episode_delays),
            'std_delay': np.std(episode_delays),
            'avg_hops': np.mean(episode_hops),
            'std_hops': np.std(episode_hops),
        }
        
        print(f"  ✓ {baseline_type.upper()} 完成 | 成功率: {results[baseline_type]['success_rate']:.2%}")
    
    return results
