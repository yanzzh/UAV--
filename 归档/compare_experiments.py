"""
================================================================================
文件名: compare_experiments.py
文件作用: 对比DQN与多种基准算法的性能
================================================================================

【使用方法】
python compare_experiments.py --checkpoint ./experiments/ts_routing_20260128_165030/checkpoints/best_model.pth

【输出】
- 成功率、延迟、跳数的对比表格
- 各算法的详细统计
"""

import os
import json
import argparse
import numpy as np
import torch
from datetime import datetime
from tabulate import tabulate

from enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from ddqn_per_agent import DoubleDQNAgent
from baseline_routing import BaselineRoutingAgent, BaselineType


class ExperimentComparator:
    """
    对比评估器 - 对比DQN与基准算法的性能
    """
    
    def __init__(self, checkpoint_path, config_path=None, output_file=None):
        """
        初始化对比评估器
        
        Args:
            checkpoint_path: str - DQN模型检查点路径
            config_path: str - 配置文件路径（可选）
            output_file: str - 输出文件路径（可选）
        """
        self.checkpoint_path = checkpoint_path
        self.output_file = output_file
        self.output_buffer = []  # 缓存输出内容
        
        # 加载配置
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                self.env_config = config['env_config']
                self.env_config['service_class'] = ServiceClass[self.env_config['service_class']]
                self.agent_config = config.get('agent_config', {})
        else:
            self.env_config = {
                'num_nodes': 40,
                'area_size': 10000.0,
                'comm_range': 2000.0,
                'max_neighbors': 8,
                'max_steps': 30,
                'node_speed_range': (10, 30),
                'service_class': ServiceClass.REAL_TIME,
                'deadline': 350.0,
            }
            self.agent_config = {
                'hidden_dim': 1024,
                'use_per': True,
                'use_dueling': True,
            }
        
        # 创建环境
        self.env = EnhancedRoutingEnv(self.env_config)
        
        # 加载DQN模型（优先使用实验配置，避免网络结构不一致）
        self.dqn_agent = DoubleDQNAgent(
            self.env.get_state_dim(),
            self.env.get_action_dim(),
            config=self.agent_config
        )
        self.dqn_agent.load(checkpoint_path)
        
        msg = f"✓ 环境加载成功: {self.env_config['num_nodes']}节点, " \
              f"业务类型: {self.env_config['service_class'].name}"
        print(msg)
        self._log(msg)
    
    def _log(self, msg):
        """添加日志消息到缓冲区"""
        self.output_buffer.append(msg)
    
    def _save_results_to_file(self):
        """保存结果到txt文件"""
        if not self.output_file:
            return
        
        try:
            os.makedirs(os.path.dirname(self.output_file) if os.path.dirname(self.output_file) else '.', exist_ok=True)
            with open(self.output_file, 'w', encoding='utf-8') as f:
                for line in self.output_buffer:
                    f.write(line + '\n')
            print(f"\n✓ 结果已保存到: {self.output_file}")
        except Exception as e:
            print(f"✗ 保存文件失败: {e}")
    
    def evaluate_algorithm(self, agent, algorithm_name, num_episodes=100, verbose=True):
        """
        评估单个算法
        
        Args:
            agent: 智能体实例（DQN或基准算法）
            algorithm_name: str - 算法名称
            num_episodes: int - 评估轮数
            verbose: bool - 是否打印进度
            
        Returns:
            dict - 评估统计结果
        """
        results = {
            'rewards': [],
            'delays': [],
            'hops': [],
            'success': 0,
            'paths': [],
        }
        
        if verbose:
            msg = f"\n评估 {algorithm_name} ({num_episodes} 轮)..."
            print(msg)
            self._log(msg)
        
        for episode in range(num_episodes):
            state_np = self.env.reset()
            state = torch.tensor(
                state_np,
                dtype=torch.float32,
                device=agent.device if hasattr(agent, 'device') else 'cpu'
            ).unsqueeze(0)
            
            total_reward = 0
            path = [self.env.current_node]
            done = False
            
            for step in range(self.env.max_steps):
                mask = self.env.get_action_mask()
                
                # DQN使用tensor state，基准算法传state_np即可（但它们都用mask）
                if isinstance(agent, DoubleDQNAgent):
                    action = agent.select_action(
                        state,
                        mask,
                        training=False,
                        env=self.env,
                        step_count=self.env.step_count
                    )
                else:
                    # 基准算法只用mask和环境信息，不用state
                    action = agent.select_action(None, mask, training=False)
                
                next_state_np, reward, done, info = self.env.step(
                    action.item() if isinstance(action, torch.Tensor) else action
                )
                
                total_reward += reward
                path.append(self.env.current_node)
                
                if done:
                    break
                
                state = torch.tensor(
                    next_state_np,
                    dtype=torch.float32,
                    device=agent.device if hasattr(agent, 'device') else 'cpu'
                ).unsqueeze(0)
                state_np = next_state_np
            
            results['rewards'].append(total_reward)
            results['delays'].append(info.get('delay', 0))
            results['hops'].append(info.get('hops', 0))
            results['paths'].append(path)
            
            if info.get('reason') in ['success', 'timeout_success']:
                results['success'] += 1
            
            # 重置基准算法状态
            if hasattr(agent, 'reset'):
                agent.reset()
            
            if verbose and (episode + 1) % 20 == 0:
                msg = f"  进度: {episode + 1}/{num_episodes} | " \
                      f"成功率: {results['success']/(episode+1):.2%}"
                print(msg)
                self._log(msg)
        
        # 计算统计
        stats = {
            'success_rate': results['success'] / num_episodes,
            'avg_reward': np.mean(results['rewards']),
            'std_reward': np.std(results['rewards']),
            'avg_delay': np.mean(results['delays']),
            'std_delay': np.std(results['delays']),
            'min_delay': np.min(results['delays']) if results['delays'] else 0,
            'max_delay': np.max(results['delays']) if results['delays'] else 0,
            'avg_hops': np.mean(results['hops']),
            'std_hops': np.std(results['hops']),
            'min_hops': np.min(results['hops']) if results['hops'] else 0,
            'max_hops': np.max(results['hops']) if results['hops'] else 0,
        }
        
        return stats
    
    def compare_all_baselines(self, num_episodes=100):
        """
        对比DQN与所有基准算法
        
        Args:
            num_episodes: int - 每个算法的评估轮数
            
        Returns:
            dict - 所有算法的结果
        """
        all_results = {}
        
        # 评估DQN
        dqn_stats = self.evaluate_algorithm(self.dqn_agent, "DQN", num_episodes)
        all_results['DQN'] = dqn_stats
        
        # 评估基准算法
        baseline_types = [
            BaselineType.RANDOM.value,
            BaselineType.GREEDY.value,
            BaselineType.SHORTEST_HOP.value,
            BaselineType.ENERGY_AWARE.value,
            BaselineType.AODV_LIKE.value,
        ]
        
        for baseline_type in baseline_types:
            baseline_agent = BaselineRoutingAgent(baseline_type, self.env)
            stats = self.evaluate_algorithm(baseline_agent, baseline_type.upper(), num_episodes)
            all_results[baseline_type.upper()] = stats
        
        # 打印对比结果
        self._print_comparison_results(all_results)
        
        return all_results
    
    def _print_comparison_results(self, all_results):
        """
        打印对比结果表格
        
        Args:
            all_results: dict - 所有算法的结果
        """
        separator = "\n" + "="*100
        title = " " * 35 + "算法对比结果"
        line = "="*100
        
        print(separator)
        print(title)
        print(line)
        self._log(separator.lstrip('\n'))
        self._log(title)
        self._log(line)
        
        # 表格1：成功率与路由质量
        print("\n【成功率与路由质量】")
        self._log("\n【成功率与路由质量】")
        headers1 = ["算法", "成功率", "平均延迟(ms)", "延迟范围(ms)", "平均跳数", "跳数范围"]
        table_data1 = []
        
        for algo_name, stats in all_results.items():
            table_data1.append([
                algo_name,
                f"{stats['success_rate']:.2%}",
                f"{stats['avg_delay']:.2f}",
                f"{stats['min_delay']:.0f}~{stats['max_delay']:.0f}",
                f"{stats['avg_hops']:.2f}",
                f"{stats['min_hops']:.0f}~{stats['max_hops']:.0f}",
            ])
        
        table_str = tabulate(table_data1, headers=headers1, tablefmt="grid")
        print(table_str)
        self._log(table_str)
        
        # 表格2：奖励统计
        print("\n【奖励统计】")
        self._log("\n【奖励统计】")
        headers2 = ["算法", "平均奖励", "奖励稳定性(std)"]
        table_data2 = []
        
        for algo_name, stats in all_results.items():
            table_data2.append([
                algo_name,
                f"{stats['avg_reward']:.2f}",
                f"{stats['std_reward']:.2f}",
            ])
        
        table_str = tabulate(table_data2, headers=headers2, tablefmt="grid")
        print(table_str)
        self._log(table_str)
        
        # 性能排名
        msg = "\n【性能排名】"
        print(msg)
        self._log(msg)
        msg = "\n🏆 成功率排名:"
        print(msg)
        self._log(msg)
        sorted_by_success = sorted(all_results.items(), 
                                  key=lambda x: x[1]['success_rate'], 
                                  reverse=True)
        for rank, (algo_name, stats) in enumerate(sorted_by_success, 1):
            msg = f"  {rank}. {algo_name:15s} - {stats['success_rate']:.2%}"
            print(msg)
            self._log(msg)
        
        msg = "\n⚡ 最低延迟排名:"
        print(msg)
        self._log(msg)
        sorted_by_delay = sorted(all_results.items(), 
                                key=lambda x: x[1]['avg_delay'])
        for rank, (algo_name, stats) in enumerate(sorted_by_delay, 1):
            msg = f"  {rank}. {algo_name:15s} - {stats['avg_delay']:.2f}ms"
            print(msg)
            self._log(msg)
        
        msg = "\n🎯 最少跳数排名:"
        print(msg)
        self._log(msg)
        sorted_by_hops = sorted(all_results.items(), 
                               key=lambda x: x[1]['avg_hops'])
        for rank, (algo_name, stats) in enumerate(sorted_by_hops, 1):
            msg = f"  {rank}. {algo_name:15s} - {stats['avg_hops']:.2f}跳"
            print(msg)
            self._log(msg)
        
        # DQN相比基准的性能改进
        if 'DQN' in all_results:
            msg = "\n【DQN性能改进】"
            print(msg)
            self._log(msg)
            dqn_stats = all_results['DQN']
            
            for algo_name in list(all_results.keys()):
                if algo_name != 'DQN':
                    other_stats = all_results[algo_name]
                    
                    success_improvement = ((dqn_stats['success_rate'] - other_stats['success_rate']) 
                                         / (other_stats['success_rate'] + 1e-6) * 100)
                    delay_improvement = ((other_stats['avg_delay'] - dqn_stats['avg_delay']) 
                                       / (other_stats['avg_delay'] + 1e-6) * 100)
                    hops_improvement = ((other_stats['avg_hops'] - dqn_stats['avg_hops']) 
                                      / (other_stats['avg_hops'] + 1e-6) * 100)
                    
                    msg = f"\n  vs {algo_name}:"
                    print(msg)
                    self._log(msg)
                    msg = f"    成功率提升: {success_improvement:+.2f}%"
                    print(msg)
                    self._log(msg)
                    msg = f"    延迟降低: {delay_improvement:+.2f}%"
                    print(msg)
                    self._log(msg)
                    msg = f"    跳数降低: {hops_improvement:+.2f}%"
                    print(msg)
                    self._log(msg)
        
        msg = "\n" + "="*100
        print(msg + "\n")
        self._log(msg)


# ========================================
# 【主程序】
# ========================================
if __name__ == "__main__":
    # 获取脚本所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_experiment_dir = os.path.join(script_dir, "experiments", "ts_routing_20260309_191225")
    
    parser = argparse.ArgumentParser(description="对比DQN与基准算法")
    parser.add_argument("--checkpoint", type=str, 
                       default=os.path.join(default_experiment_dir, "checkpoints", "final_model.pth"),
                       help="DQN模型检查点路径")
    parser.add_argument("--config", type=str,
                       default=os.path.join(default_experiment_dir, "config.json"),
                       help="配置文件路径")
    parser.add_argument("--episodes", type=int, default=100,
                       help="每个算法的评估轮数")
    
    args = parser.parse_args()
    
    # 检查文件存在性
    if not os.path.exists(args.checkpoint):
        print(f"❌ 错误：检查点文件不存在: {args.checkpoint}")
        import sys
        sys.exit(1)
    
    # 生成输出文件路径
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(script_dir, f"compare_results_{timestamp}.txt")
    
    # 创建对比评估器
    comparator = ExperimentComparator(args.checkpoint, args.config, output_file=output_file)
    
    # 执行对比
    separator = "\n" + "="*100
    title = " " * 30 + "开始DQN vs 基准算法对比实验"
    line = "="*100
    
    print(separator)
    print(title)
    print(line)
    comparator._log(separator.lstrip('\n'))
    comparator._log(title)
    comparator._log(line)
    
    results = comparator.compare_all_baselines(num_episodes=args.episodes)
    
    msg = "\n✓ 对比实验完成！"
    print(msg)
    comparator._log(msg)
    
    # 保存结果到文件
    comparator._save_results_to_file()
