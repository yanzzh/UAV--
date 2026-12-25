"""
验证优化效果 - 对比原配置vs优化配置的性能
"""
import time
import sys
from enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from ts_gnn_router import TSGNNRouterAgent


def benchmark_config(config_name, num_nodes, graph_max_nodes, hidden_dim, num_layers, steps=10):
    """基准测试一个配置"""
    print(f"\n{'='*70}")
    print(f"测试: {config_name}")
    print(f"  - num_nodes={num_nodes}, graph_max_nodes={graph_max_nodes}")
    print(f"  - hidden_dim={hidden_dim}, num_layers={num_layers}")
    print(f"{'='*70}\n")
    
    env_config = {
        'num_nodes': num_nodes,
        'area_size': 10000.0,
        'comm_range': 2000.0,
        'max_neighbors': min(6, num_nodes // 5),
        'graph_max_nodes': graph_max_nodes,
        'graph_node_feature_dim': 8 if num_nodes <= 30 else 11,
        'graph_edge_feature_dim': 5 if num_nodes <= 30 else 7,
        'max_steps': 30,
        'service_class': ServiceClass.REAL_TIME,
        'deadline': 350.0,
    }
    
    agent_config = {
        'node_feature_dim': 8 if num_nodes <= 30 else 11,
        'edge_feature_dim': 5 if num_nodes <= 30 else 7,
        'action_dim': min(6, num_nodes // 5),
        'hidden_dim': hidden_dim,
        'num_layers': num_layers,
        'gamma': 0.995,
        'lr': 1e-4,
        'batch_size': 128,
        'memory_size': 50000,
        'eps_start': 1.0,
        'eps_end': 0.05,
        'eps_decay': 12000,
        'tau': 0.005,
    }
    
    env = EnhancedRoutingEnv(env_config)
    agent = TSGNNRouterAgent(agent_config)
    
    step_times = []
    
    for ep in range(steps):
        env.reset()
        obs = env.get_graph_observation()
        
        for _ in range(env.max_steps):
            t0 = time.time()
            action = agent.select_action(obs, training=False)
            _, _, done, _ = env.step(action)
            dt = time.time() - t0
            step_times.append(dt)
            
            if done:
                break
            obs = env.get_graph_observation()
    
    import numpy as np
    step_times = np.array(step_times)
    
    print(f"✓ 完成 {len(step_times)} 个steps")
    print(f"  平均耗时: {step_times.mean()*1000:.2f}ms/step")
    print(f"  最大耗时: {step_times.max()*1000:.2f}ms/step")
    print(f"  P95耗时:  {np.percentile(step_times, 95)*1000:.2f}ms/step")
    
    # 估算训练时间
    est_epoch_time = step_times.mean() * 30  # 假设每epoch 30步
    est_1000_epoch = est_epoch_time * 1000
    
    print(f"\n📈 预期训练时间(估算):")
    print(f"  单epoch: {est_epoch_time:.2f}s")
    print(f"  1000 epochs: {est_1000_epoch/3600:.2f}小时")
    
    return step_times.mean()


if __name__ == '__main__':
    print("🔍 性能优化对比测试\n")
    
    # 原配置
    t1 = benchmark_config(
        "原配置 (40节点, 256隐层)",
        num_nodes=40,
        graph_max_nodes=25,
        hidden_dim=256,
        num_layers=3,
        steps=5
    )
    
    # 优化配置
    t2 = benchmark_config(
        "优化配置 (30节点, 128隐层)",
        num_nodes=30,
        graph_max_nodes=18,
        hidden_dim=128,
        num_layers=2,
        steps=5
    )
    
    # 激进优化
    t3 = benchmark_config(
        "激进优化 (20节点, 64隐层)",
        num_nodes=20,
        graph_max_nodes=12,
        hidden_dim=64,
        num_layers=1,
        steps=5
    )
    
    print("\n" + "="*70)
    print("【总结】")
    print("="*70)
    print(f"原配置:     {t1*1000:.2f}ms/step  (基准)")
    print(f"优化配置:   {t2*1000:.2f}ms/step  (加速 {t1/t2:.1f}倍)")
    print(f"激进优化:   {t3*1000:.2f}ms/step  (加速 {t1/t3:.1f}倍)")
    print(f"\n推荐: 使用优化配置，平衡性能与准确度")
