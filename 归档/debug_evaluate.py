"""
调试版评估脚本 - 详细输出DQN的决策过程

用于诊断：为什么明明有连通路径，DQN却找不到？
"""

import sys
import os
import torch
import numpy as np

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(__file__))

from enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from ddqn_per_agent import DoubleDQNAgent


def debug_episode(env, agent, max_visualize_steps=15):
    """运行一轮评估，输出详细的决策过程"""
    
    state_np = env.reset()
    state = torch.tensor(state_np, dtype=torch.float32, device=agent.device).unsqueeze(0)
    
    print("\n" + "="*100)
    print(f"【开始路由】源节点: {env.source} → 目标节点: {env.destination}")
    print(f"直线距离: {np.linalg.norm(env.node_positions[env.destination] - env.node_positions[env.source]):.2f}m")
    print("="*100)
    
    path = [env.current_node]
    done = False
    
    for step in range(env.max_steps):
        # 获取当前节点信息
        current_pos = env.node_positions[env.current_node]
        dest_pos = env.node_positions[env.destination]
        dist_to_dest = np.linalg.norm(dest_pos - current_pos)
        
        # 获取邻居信息
        neighbors = env._get_neighbors()
        
        if step < max_visualize_steps:
            print(f"\n{'─'*100}")
            print(f"步骤 {step+1} | 当前节点: {env.current_node} | 距目标: {dist_to_dest:.2f}m | 累计延迟: {env.accumulated_delay:.2f}ms")
            print(f"{'─'*100}")
            
            # 打印邻居详情
            print(f"\n可用邻居 ({len(neighbors)}个):")
            for i, (neighbor_id, link_quality) in enumerate(neighbors):
                neighbor_pos = env.node_positions[neighbor_id]
                dist_neighbor_to_dest = np.linalg.norm(dest_pos - neighbor_pos)
                
                # 检查visited状态
                visited_penalty = env.get_visited_decay_penalty(neighbor_id, env.step_count)
                last_visit = env.visited_times.get(neighbor_id, -1)
                
                # 检查是否在cooldown中
                cooldown_active = False
                if env.enable_recent_visit_hard_mask and neighbor_id in env.visited_times:
                    step_diff = env.step_count - env.visited_times[neighbor_id]
                    if step_diff <= env.recent_visit_cooldown_steps:
                        cooldown_active = True
                
                print(f"  [{i}] 节点{neighbor_id:2d} | "
                      f"距目标: {dist_neighbor_to_dest:7.2f}m | "
                      f"链路质量: {link_quality.get_score():.3f} | "
                      f"访问惩罚: {visited_penalty:.3f} | "
                      f"上次访问: step_{last_visit if last_visit >= 0 else 'never'} | "
                      f"{'[COOLDOWN]' if cooldown_active else '[OK]'}")
        
        # 获取动作掩码
        mask = env.get_action_mask()
        
        if step < max_visualize_steps:
            print(f"\n动作掩码: {mask}")
            valid_actions = [i for i, m in enumerate(mask) if m == 1]
            print(f"有效动作索引: {valid_actions}")
        
        # 获取Q值
        with torch.no_grad():
            agent.policy_net.eval()
            q_values_raw = agent.policy_net(state).cpu().numpy()[0]
            agent.policy_net.train()
        
        # 计算调整后的Q值（应用visited惩罚）
        q_values_adjusted = q_values_raw.copy()
        for i, (neighbor_id, _) in enumerate(neighbors):
            penalty = env.get_visited_decay_penalty(neighbor_id, env.step_count)
            q_values_adjusted[i] -= env.visited_decay_lambda * penalty
        
        # 应用mask
        q_values_masked = q_values_adjusted.copy()
        for i in range(len(mask)):
            if mask[i] == 0:
                q_values_masked[i] = -np.inf
        
        if step < max_visualize_steps:
            print(f"\nQ值分析:")
            for i in range(len(neighbors)):
                neighbor_id = neighbors[i][0] if i < len(neighbors) else -1
                print(f"  动作[{i}] 节点{neighbor_id:2d}: "
                      f"原始Q={q_values_raw[i]:7.3f} | "
                      f"惩罚后={q_values_adjusted[i]:7.3f} | "
                      f"mask后={q_values_masked[i]:7.3f} | "
                      f"{'[CHOSEN]' if i == np.argmax(q_values_masked) else ''}")
        
        # 选择动作（贪婪）
        action = agent.select_action(state, mask, training=False, env=env, step_count=env.step_count)
        action_idx = action.item()
        
        if step < max_visualize_steps:
            chosen_neighbor_id = neighbors[action_idx][0] if action_idx < len(neighbors) else -1
            print(f"\n➤ DQN选择: 动作[{action_idx}] → 节点{chosen_neighbor_id}")
            print(f"  (Q值: {q_values_masked[action_idx]:.3f})")
        
        # 执行动作
        next_state_np, reward, done, info = env.step(action_idx)
        path.append(env.current_node)
        
        if step < max_visualize_steps:
            print(f"  奖励: {reward:.3f}")
        
        if done:
            break
        
        state = torch.tensor(next_state_np, dtype=torch.float32, device=agent.device).unsqueeze(0)
    
    # 输出结果
    print(f"\n{'='*100}")
    print(f"【路由结束】")
    print(f"  最终状态: {info.get('reason', 'unknown')}")
    print(f"  路径: {' → '.join(map(str, path))}")
    print(f"  跳数: {info.get('hops', 0)}")
    print(f"  延迟: {info.get('delay', 0):.2f}ms")
    print(f"  是否到达: {'YES' if env.current_node == env.destination else 'NO'}")
    print("="*100)
    
    return path, info


def main():
    """主函数"""
    # 找最新模型
    workspace_dir = os.path.dirname(__file__)
    checkpoint_path = os.path.join(workspace_dir, 
                                   "experiments/ts_routing_20260306_191020/checkpoints/best_model.pth")
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ 模型文件不存在: {checkpoint_path}")
        return
    
    # 环境配置
    env_config = {
        'num_nodes': 40,
        'area_size': 10000.0,
        'comm_range': 2000.0,
        'max_neighbors': 8,
        'max_steps': 30,
        'node_speed_range': (10, 30),
        'service_class': ServiceClass.REAL_TIME,
        'deadline': 350.0,
    }
    
    # Agent配置
    agent_config = {
        'gamma': 0.99,
        'lr': 2e-5,
        'batch_size': 1024,
        'memory_size': 200000,
        'target_update': None,
        'tau': 0.0005,
        'eps_start': 1.0,
        'eps_end': 0.01,
        'eps_decay': 7000,
        'hidden_dim': 1024,
        'use_per': True,
        'use_dueling': True,
    }
    
    # 创建环境和Agent
    env = EnhancedRoutingEnv(env_config)
    agent = DoubleDQNAgent(env.get_state_dim(), env.get_action_dim(), agent_config)
    agent.load(checkpoint_path)
    
    print(f"[OK] 模型加载成功: {checkpoint_path}")
    print(f"[OK] 环境配置: {env_config['num_nodes']}节点, max_steps={env_config['max_steps']}, deadline={env_config['deadline']}ms")
    print(f"[OK] 反回环配置: 硬mask={env.enable_recent_visit_hard_mask}, cooldown={env.recent_visit_cooldown_steps}步, 软惩罚lambda={env.visited_decay_lambda}")
    
    # 运行多轮查看
    num_test_episodes = 3
    for episode in range(num_test_episodes):
        print(f"\n\n{'#'*100}")
        print(f"# 测试轮次 {episode+1}/{num_test_episodes}")
        print(f"{'#'*100}")
        path, info = debug_episode(env, agent, max_visualize_steps=15)
        
        input("\n按回车继续下一轮...")


if __name__ == "__main__":
    main()
