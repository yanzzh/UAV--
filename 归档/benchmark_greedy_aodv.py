"""
基准对标脚本 - 与贪心算法和AODV对比DQN性能
Benchmark: Compare DQN vs Greedy vs AODV
"""
import os
import numpy as np
import torch
from datetime import datetime

from enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from ddqn_per_agent import DoubleDQNAgent


class GreedyAgent:
    """贪心算法：每步选择离目标最近的邻居"""
    
    def __init__(self, env):
        self.env = env
    
    def select_action(self, state=None, mask=None):
        """选择离目标最近的合法邻居"""
        neighbors = self.env._get_neighbors()
        
        if not neighbors:
            return None
        
        # 找离目标最近的邻居
        best_neighbor = None
        best_dist = float('inf')
        
        for neighbor_id, _ in neighbors:
            dist = self.env._get_distance(neighbor_id, self.env.destination)
            if dist < best_dist:
                best_dist = dist
                best_neighbor = neighbor_id
        
        # 找到邻居在候选列表中的索引
        for i, (nid, _) in enumerate(neighbors):
            if nid == best_neighbor:
                return i
        
        return 0  # 备选


class AODVAgent:
    """简化AODV：优先选距离近的，其次选链路质量好的"""
    
    def __init__(self, env):
        self.env = env
    
    def select_action(self, state=None, mask=None):
        """结合距离和链路质量的启发式算法"""
        neighbors = self.env._get_neighbors()
        
        if not neighbors:
            return None
        
        # 计算综合评分：70% 距离 + 30% 链路质量
        best_idx = 0
        best_score = -float('inf')
        
        for i, (neighbor_id, link_quality) in enumerate(neighbors):
            dist = self.env._get_distance(neighbor_id, self.env.destination)
            
            # 距离评分（越小越好，反向）
            dist_score = 1.0 - (dist / self.env.area_size)  # 0~1
            
            # 链路质量评分
            quality_score = link_quality.get_score()  # 0~1
            
            # 综合评分
            score = dist_score * 0.7 + quality_score * 0.3
            
            if score > best_score:
                best_score = score
                best_idx = i
        
        return best_idx


class Benchmarker:
    """性能基准测试"""
    
    def __init__(self, env_config, model_path=None):
        self.env_config = env_config
        self.model_path = model_path
        
        # 创建环境
        self.env = EnhancedRoutingEnv(env_config)
        
        # 创建三个智能体
        self.greedy_agent = GreedyAgent(self.env)
        self.aodv_agent = AODVAgent(self.env)
        
        # DQN智能体（可选）
        if model_path and os.path.exists(model_path):
            self.dqn_agent = DoubleDQNAgent(
                self.env.get_state_dim(),
                self.env.get_action_dim()
            )
            self.dqn_agent.load(model_path)
            self.has_dqn = True
        else:
            self.dqn_agent = None
            self.has_dqn = False
    
    def run_episode(self, agent, agent_name="Unknown"):
        """运行一个episode"""
        state_np = self.env.reset()
        
        if self.has_dqn and agent_name == "DQN":
            state = torch.tensor(
                state_np, dtype=torch.float32, device=self.dqn_agent.device
            ).unsqueeze(0)
        
        total_reward = 0
        done = False
        
        for step in range(self.env_config['max_steps']):
            mask = self.env.get_action_mask()
            
            # 选择动作（三种不同的代理）
            if agent_name == "DQN":
                action = self.dqn_agent.select_action(
                    state, mask, training=False,
                    env=self.env, step_count=self.env.step_count
                ).item()
            else:
                action = agent.select_action(mask=mask)
                if action is None:
                    break
            
            # 执行动作
            next_state_np, reward, done, info = self.env.step(action)
            total_reward += reward
            
            if done:
                return {
                    'reward': total_reward,
                    'delay': info.get('delay', 0),
                    'hops': info.get('hops', 0),
                    'success': info.get('reason') in ['success', 'timeout_success'],
                    'on_time': info.get('reason') == 'success',
                    'reason': info.get('reason', 'unknown'),
                }
            
            if agent_name == "DQN":
                state = torch.tensor(
                    next_state_np, dtype=torch.float32, device=self.dqn_agent.device
                ).unsqueeze(0)
        
        # 超步数
        return {
            'reward': total_reward,
            'delay': info.get('delay', 0),
            'hops': info.get('hops', 0),
            'success': False,
            'on_time': False,
            'reason': 'max_steps',
        }
    
    def benchmark(self, num_episodes=200):
        """运行基准测试"""
        print("=" * 80)
        print("性能基准对标 - DQN vs 贪心 vs AODV")
        print("=" * 80)
        print(f"配置: {self.env_config['num_nodes']}节点, "
              f"deadline={self.env_config['deadline']}ms, "
              f"max_steps={self.env_config['max_steps']}")
        print(f"测试轮数: {num_episodes}\n")
        
        agents_to_test = [
            ("Greedy", self.greedy_agent),
            ("AODV", self.aodv_agent),
        ]
        
        if self.has_dqn:
            agents_to_test.append(("DQN", self.dqn_agent))
        
        results = {}
        
        for agent_name, agent in agents_to_test:
            print(f"正在测试 {agent_name}...")
            
            agent_results = {
                'rewards': [],
                'delays': [],
                'hops': [],
                'success': 0,
                'on_time': 0,
            }
            
            for ep in range(num_episodes):
                result = self.run_episode(agent, agent_name)
                
                agent_results['rewards'].append(result['reward'])
                agent_results['delays'].append(result['delay'])
                agent_results['hops'].append(result['hops'])
                
                if result['success']:
                    agent_results['success'] += 1
                    if result['on_time']:
                        agent_results['on_time'] += 1
                
                if (ep + 1) % 50 == 0:
                    print(f"  进度: {ep+1}/{num_episodes}")
            
            results[agent_name] = agent_results
        
        # 打印对比结果
        print("\n" + "=" * 80)
        print("对比结果")
        print("=" * 80 + "\n")
        
        # 表格头
        print(f"{'算法':<15} {'成功率':<12} {'按时率':<12} "
              f"{'平均延迟':<15} {'平均跳数':<12}")
        print("-" * 70)
        
        # 数据行
        for agent_name in results.keys():
            stats = results[agent_name]
            success_rate = stats['success'] / num_episodes
            on_time_rate = stats['on_time'] / num_episodes
            avg_delay = np.mean(stats['delays'])
            avg_hops = np.mean(stats['hops'])
            
            print(f"{agent_name:<15} {success_rate:>10.2%}   {on_time_rate:>10.2%}   "
                  f"{avg_delay:>12.2f} ms   {avg_hops:>10.2f}")
        
        # 最优指标
        print("\n" + "=" * 80)
        print("最优指标")
        print("=" * 80)
        
        # 成功率最高
        best_success = max(results.items(), key=lambda x: x[1]['success'])
        print(f"✅ 成功率最高: {best_success[0]} ({best_success[1]['success']/num_episodes:.2%})")
        
        # 延迟最低
        best_delay = min(results.items(), key=lambda x: np.mean(x[1]['delays']))
        print(f"⚡ 延迟最低: {best_delay[0]} ({np.mean(best_delay[1]['delays']):.2f}ms)")
        
        # 跳数最少
        best_hops = min(results.items(), key=lambda x: np.mean(x[1]['hops']))
        print(f"🎯 跳数最少: {best_hops[0]} ({np.mean(best_hops[1]['hops']):.2f})")
        
        print("\n")
        
        return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="对标贪心/AODV")
    parser.add_argument("--model", type=str, default=None,
                       help="DQN模型路径")
    parser.add_argument("--episodes", type=int, default=200,
                       help="测试轮数")
    args = parser.parse_args()
    
    # 环境配置（与训练环境完全一致）
    env_config = {
        'num_nodes': 40,
        'area_size': 10000.0,
        'comm_range': 2000.0,
        'max_neighbors': 8,
        'max_steps': 30,           # 与训练环境一致
        'node_speed_range': (10, 30),
        'service_class': ServiceClass.REAL_TIME,
        'deadline': 350.0,         # 与训练环境一致
    }
    
    # 创建基准测试器
    benchmarker = Benchmarker(env_config, args.model)
    
    # 运行测试
    benchmarker.benchmark(args.episodes)
