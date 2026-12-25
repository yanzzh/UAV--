"""
可视化工具 - 路由路径和网络拓扑可视化
Visualization Tools for Routing Paths and Network Topology
"""
import os
from datetime import datetime
from typing import Any, Optional

import numpy as np
import matplotlib.pyplot as plt
import torch

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass

# 解决中文标题/标签乱码
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class RoutingVisualizer:
    """路由可视化工具"""
    
    def __init__(self, env: EnhancedRoutingEnv, agent: Optional[Any] = None):
        self.env = env
        self.agent = agent
        
    def visualize_topology(self, save_path=None, show_edges=True):
        """可视化当前网络拓扑"""
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # 绘制通信范围圆
        for i in range(self.env.num_nodes):
            circle = plt.Circle(
                self.env.node_positions[i], 
                self.env.comm_range, 
                color='lightblue', 
                alpha=0.1,
                fill=True
            )
            ax.add_patch(circle)
        
        # 绘制边（通信链路）
        if show_edges:
            for i in range(self.env.num_nodes):
                for j in range(i + 1, self.env.num_nodes):
                    dist = self.env._get_distance(i, j)
                    if dist <= self.env.comm_range:
                        link_quality = self.env._calculate_link_quality(i, j)
                        score = link_quality.get_score()
                        
                        # 链路质量越好，线越粗，颜色越绿
                        ax.plot(
                            [self.env.node_positions[i][0], self.env.node_positions[j][0]],
                            [self.env.node_positions[i][1], self.env.node_positions[j][1]],
                            'g-', 
                            alpha=score * 0.5,
                            linewidth=score * 2
                        )
        
        # 绘制节点
        for i in range(self.env.num_nodes):
            x, y = self.env.node_positions[i]
            
            if i == self.env.source:
                # 起点：绿色五角星
                ax.plot(x, y, 'g*', markersize=20, label='Source')
            elif i == self.env.destination:
                # 终点：红色五角星
                ax.plot(x, y, 'r*', markersize=20, label='Destination')
            else:
                # 普通节点：蓝色圆点
                ax.plot(x, y, 'bo', markersize=10)
            
            # 节点ID标注
            ax.text(x, y + 30, str(i), fontsize=12, ha='center')
            
            # 速度箭头
            if i not in [self.env.source, self.env.destination]:
                vx, vy = self.env.node_velocities[i] * 10  # 放大以便可见
                ax.arrow(x, y, vx, vy, head_width=15, head_length=10, fc='orange', ec='orange', alpha=0.6)
        
        ax.set_xlim(-50, self.env.area_size + 50)
        ax.set_ylim(-50, self.env.area_size + 50)
        ax.set_aspect('equal')
        ax.set_xlabel('X (m)', fontsize=14)
        ax.set_ylabel('Y (m)', fontsize=14)
        ax.set_title(f'UAV Network Topology ({self.env.num_nodes} nodes)', fontsize=16)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"拓扑图已保存到: {save_path}")
        
        plt.show()
    def visualize_path(self, path, save_path=None):
        """可视化路由路径"""
        # 防御性检查：路径过短
        if len(path) < 2:
            print(f"⚠️ 路径过短（仅{len(path)}节点），跳过可视化")
            return
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # 绘制所有节点
        for i in range(self.env.num_nodes):
            x, y = self.env.node_positions[i]
            
            if i == self.env.source:
                ax.plot(x, y, 'g*', markersize=20, label='Source')
            elif i == self.env.destination:
                ax.plot(x, y, 'r*', markersize=20, label='Destination')
            elif i in path:
                ax.plot(x, y, 'ro', markersize=12, label='Path Node' if i == path[1] else '')
            else:
                ax.plot(x, y, 'bo', markersize=8, alpha=0.3)
            
            ax.text(x, y + 30, str(i), fontsize=12, ha='center')
        
        # 绘制路径
        path_delay = 0
        for idx in range(len(path) - 1):
            i, j = path[idx], path[idx + 1]
            
            # 计算链路质量
            link_quality = self.env._calculate_link_quality(i, j)
            path_delay += link_quality.delay
            
            # 绘制路径箭头
            x1, y1 = self.env.node_positions[i]
            x2, y2 = self.env.node_positions[j]
            
            ax.annotate('', 
                       xy=(x2, y2), 
                       xytext=(x1, y1),
                       arrowprops=dict(
                           arrowstyle='->', 
                           lw=3, 
                           color='red',
                           alpha=0.7
                       ))
            
            # 标注跳数和延迟
            mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mid_x, mid_y, f'{idx+1}\n{link_quality.delay:.1f}ms', 
                   fontsize=10, ha='center', 
                   bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))
        
        # 路径信息
        success = path[-1] == self.env.destination
        on_time = path_delay <= self.env.deadline
        
        title = f"Routing Path (Hops: {len(path)-1}, Delay: {path_delay:.2f}ms)\n"
        title += f"Status: {'✓ SUCCESS' if success else '✗ FAILED'}"
        if success:
            title += f" | {'✓ ON-TIME' if on_time else '✗ TIMEOUT'}"
        
        ax.set_xlim(-50, self.env.area_size + 50)
        ax.set_ylim(-50, self.env.area_size + 50)
        ax.set_aspect('equal')
        ax.set_xlabel('X (m)', fontsize=14)
        ax.set_ylabel('Y (m)', fontsize=14)
        ax.set_title(title, fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"路径图已保存到: {save_path}")
        
        plt.show()
    
    def test_and_visualize(self, save_dir=None):
        """测试向量状态智能体并可视化结果。"""
        if self.agent is None:
            print("错误：未提供智能体！")
            return
        
        # 重置环境
        state_np = self.env.reset()
        state = torch.tensor(
            state_np, dtype=torch.float32, device=self.agent.device
        ).unsqueeze(0)
        
        # 先可视化初始拓扑
        if save_dir:
            self.visualize_topology(f"{save_dir}/topology.png")
        else:
            self.visualize_topology()
        
        # 执行路由
        path = [self.env.current_node]
        done = False
        step = 0
        
        print("\n开始测试路由...")
        print(f"起点: {self.env.source}, 终点: {self.env.destination}")
        print(f"业务类型: {self.env.service_class.name}, Deadline: {self.env.deadline}ms")
        print("-" * 60)
        
        while not done and step < self.env.max_steps:
            mask = self.env.get_action_mask()
            action = self.agent.select_action(state, mask, training=False,
                                             env=self.env, step_count=self.env.step_count)
            
            next_state_np, reward, done, info = self.env.step(action.item())
            path.append(self.env.current_node)
            
            print(f"步 {step+1}: 节点 {path[-2]} -> {path[-1]} | "
                  f"奖励: {reward:.2f} | "
                  f"累积延迟: {info['delay']:.2f}ms")
            
            if done:
                print("-" * 60)
                print(f"终止原因: {info['reason']}")
                print(f"总跳数: {info['hops']}")
                print(f"总延迟: {info['delay']:.2f}ms")
                print(f"完整路径: {path}")
                break
            
            state = torch.tensor(
                next_state_np, dtype=torch.float32, device=self.agent.device
            ).unsqueeze(0)
            step += 1
        
        # 可视化路径
        if save_dir:
            self.visualize_path(path, f"{save_dir}/path.png")
        else:
            self.visualize_path(path)
        
        return path, info
    
    def compare_algorithms(self, agents_dict, num_tests=10, save_path=None):
        """对比向量状态算法的性能，并可选保存柱状图。"""
        results = {}
        
        for name, agent in agents_dict.items():
            print(f"\n测试 {name}...")
            success = 0
            on_time = 0
            total_hops = []
            total_delays = []
            
            for _ in range(num_tests):
                state_np = self.env.reset()
                state = torch.tensor(
                    state_np, dtype=torch.float32, device=agent.device
                ).unsqueeze(0)
                
                done = False
                step = 0
                
                while not done and step < self.env.max_steps:
                    mask = self.env.get_action_mask()
                    action = agent.select_action(state, mask, training=False,
                                                env=self.env, step_count=self.env.step_count)
                    next_state_np, reward, done, info = self.env.step(action.item())
                    
                    if done:
                        if info['reason'] in ['success', 'timeout_success']:
                            success += 1
                            total_hops.append(info['hops'])
                            total_delays.append(info['delay'])
                            if info['reason'] == 'success':
                                on_time += 1
                        break
                    
                    state = torch.tensor(
                        next_state_np, dtype=torch.float32, device=agent.device
                    ).unsqueeze(0)
                    step += 1
            
            results[name] = {
                'success_rate': success / num_tests,
                'on_time_rate': on_time / num_tests,
                'avg_hops': np.mean(total_hops) if total_hops else 0,
                'avg_delay': np.mean(total_delays) if total_delays else 0,
            }
        
        # 绘制对比图
        self._plot_comparison(results, save_path=save_path)
        
        return results
    
    def _plot_comparison(self, results, save_path=None):
        """绘制算法对比图"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        algorithms = list(results.keys())
        
        # 成功率
        success_rates = [results[alg]['success_rate'] for alg in algorithms]
        axes[0, 0].bar(algorithms, success_rates, color='skyblue')
        axes[0, 0].set_ylabel('Success Rate')
        axes[0, 0].set_title('Success Rate Comparison')
        axes[0, 0].set_ylim([0, 1])
        
        # 按时率
        on_time_rates = [results[alg]['on_time_rate'] for alg in algorithms]
        axes[0, 1].bar(algorithms, on_time_rates, color='lightgreen')
        axes[0, 1].set_ylabel('On-Time Rate')
        axes[0, 1].set_title('On-Time Rate Comparison')
        axes[0, 1].set_ylim([0, 1])
        
        # 平均跳数
        avg_hops = [results[alg]['avg_hops'] for alg in algorithms]
        axes[1, 0].bar(algorithms, avg_hops, color='salmon')
        axes[1, 0].set_ylabel('Average Hops')
        axes[1, 0].set_title('Average Hops Comparison')
        
        # 平均延迟
        avg_delays = [results[alg]['avg_delay'] for alg in algorithms]
        axes[1, 1].bar(algorithms, avg_delays, color='gold')
        axes[1, 1].set_ylabel('Average Delay (ms)')
        axes[1, 1].set_title('Average Delay Comparison')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"对比图已保存到: {save_path}")
        plt.show()


def plot_parameter_sweep_curves(sweep_results, x_values, save_path=None,
                                x_label='X Axis', title='Parameter Sweep Comparison'):
    """绘制参数扫图：成功率与端到端时延双折线图。"""
    if not sweep_results:
        raise ValueError('sweep_results 不能为空')

    algorithms = list(next(iter(sweep_results.values())).keys())
    x_values = list(x_values)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    style_cycle = ['o-', 's-', '^-', 'D-', 'x-', '*-']

    for idx, algo_name in enumerate(algorithms):
        style = style_cycle[idx % len(style_cycle)]
        success_curve = [sweep_results[x][algo_name]['success_rate'] for x in x_values]
        delay_curve = [sweep_results[x][algo_name]['avg_delay'] for x in x_values]

        axes[0].plot(x_values, success_curve, style, linewidth=2, markersize=5, label=algo_name)
        axes[1].plot(x_values, delay_curve, style, linewidth=2, markersize=5, label=algo_name)

    axes[0].set_title('Delivery Success Rate')
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel('Success Rate')
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title('End-to-End Delay')
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel('Delay (ms)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle(title, fontsize=15)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"参数扫图已保存到: {save_path}")

    plt.show()


if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    run_dir = os.path.join(script_dir, "runs", "visualize", datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    os.makedirs(run_dir, exist_ok=True)

    env_config = {
        'num_nodes': 40,
        'area_size': 10000.0,
        'comm_range': 3000.0,
        'max_neighbors': 8,
        'service_class': ServiceClass.REAL_TIME,
        'deadline': 500.0,
    }
    env = EnhancedRoutingEnv(env_config)
    env.reset()

    visualizer = RoutingVisualizer(env)
    visualizer.visualize_topology(save_path=os.path.join(run_dir, "topology.png"))
    print("已生成基础拓扑图。完整路径可视化请从 evaluate_gnn_router.py 或 evaluate.py 调用。")
