"""
性能诊断脚本 - 检查卡主原因：CPU不足 vs 代码问题
用法: python diagnose_performance.py
"""
import time
import psutil
import numpy as np
import torch
from enhanced_routing_env import EnhancedRoutingEnv
from ts_gnn_router import TSGNNRouterAgent


def get_cpu_gpu_info():
    """获取CPU和GPU信息"""
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory_info = psutil.virtual_memory()
    
    gpu_info = "未使用"
    try:
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / 1e9  # GB
            gpu_max = torch.cuda.get_device_properties(0).total_memory / 1e9
            gpu_percent = (gpu_memory / gpu_max) * 100
            gpu_info = f"GPU: {gpu_percent:.1f}% ({gpu_memory:.2f}/{gpu_max:.2f}GB)"
    except:
        pass
    
    return {
        'cpu_percent': cpu_percent,
        'memory_percent': memory_info.percent,
        'memory_gb': memory_info.used / 1e9,
        'gpu_info': gpu_info,
    }


def diagnose_reset_time(num_resets=20):
    """诊断reset耗时"""
    print("\n" + "="*80)
    print("【阶段1】环境重置耗时分析")
    print("="*80)
    
    env = EnhancedRoutingEnv()
    times = []
    
    for i in range(num_resets):
        t0 = time.time()
        env.reset()
        dt = time.time() - t0
        times.append(dt)
        
        info = get_cpu_gpu_info()
        print(f"  Reset {i+1:2d}: {dt*1000:6.2f}ms | CPU:{info['cpu_percent']:5.1f}% "
              f"| RAM:{info['memory_percent']:5.1f}% | {info['gpu_info']}")
        
        if dt > 1.0:
            print(f"  ⚠️ 警告：此次reset耗时 {dt*1000:.0f}ms，超过1秒!")
    
    times = np.array(times)
    print(f"\n📊 Reset统计:")
    print(f"  平均耗时: {times.mean()*1000:.2f}ms")
    print(f"  最大耗时: {times.max()*1000:.2f}ms (第{times.argmax()+1}次)")
    print(f"  最小耗时: {times.min()*1000:.2f}ms")
    print(f"  标准差:   {times.std()*1000:.2f}ms")
    
    if times.max() > 0.5:
        print(f"  ❌ 检测到reset存在显著卡顿，可能与连通拓扑采样有关")
        return False
    else:
        print(f"  ✅ reset性能正常")
        return True


def diagnose_step_time(num_episodes=5, steps_per_ep=30):
    """诊断step耗时"""
    print("\n" + "="*80)
    print("【阶段2】单步执行耗时分析")
    print("="*80)
    
    env = EnhancedRoutingEnv()
    agent = TSGNNRouterAgent()
    
    step_times = []
    ep_times = []
    
    for ep in range(num_episodes):
        t_ep_start = time.time()
        env.reset()
        obs = env.get_graph_observation()
        
        for step in range(steps_per_ep):
            t0 = time.time()
            action = agent.select_action(obs, training=False)
            _, reward, done, info = env.step(action)
            dt = time.time() - t0
            step_times.append(dt)
            
            if dt > 0.1:
                print(f"  Ep{ep+1} Step{step+1}: ⚠️ {dt*1000:.2f}ms (action:{dt*0.3:.2f}ms "
                      f"+ step:{dt*0.7:.2f}ms)")
            
            if done:
                break
            obs = env.get_graph_observation()
        
        t_ep = time.time() - t_ep_start
        ep_times.append(t_ep)
        info = get_cpu_gpu_info()
        print(f"  Episode {ep+1}: {t_ep:.2f}s | CPU:{info['cpu_percent']:5.1f}% "
              f"| RAM:{info['memory_percent']:5.1f}%")
    
    step_times = np.array(step_times)
    ep_times = np.array(ep_times)
    
    print(f"\n📊 Step统计:")
    print(f"  平均耗时: {step_times.mean()*1000:.2f}ms")
    print(f"  最大耗时: {step_times.max()*1000:.2f}ms")
    print(f"  P95耗时:  {np.percentile(step_times, 95)*1000:.2f}ms")
    print(f"  P99耗时:  {np.percentile(step_times, 99)*1000:.2f}ms")
    
    print(f"\n📊 Episode统计:")
    print(f"  平均耗时: {ep_times.mean():.2f}s")
    print(f"  最大耗时: {ep_times.max():.2f}s")
    
    if step_times.max() > 0.2:
        print(f"  ❌ 检测到step存在显著卡顿")
        return False
    else:
        print(f"  ✅ step性能正常")
        return True


def diagnose_optimization_time(batch_size=32, num_batches=5):
    """诊断模型优化耗时"""
    print("\n" + "="*80)
    print("【阶段3】模型优化耗时分析")
    print("="*80)
    
    agent = TSGNNRouterAgent()
    env = EnhancedRoutingEnv()
    
    # 预热存储池
    print("  预热存储池...")
    for _ in range(200):
        env.reset()
        obs = env.get_graph_observation()
        for _ in range(5):
            action = agent.select_action(obs, training=False)
            _, reward, done, info = env.step(action)
            if done:
                break
            obs = env.get_graph_observation()
            agent.store_transition(obs, action, obs, reward)
    
    print("  开始优化...")
    opt_times = []
    for batch_idx in range(num_batches):
        t0 = time.time()
        loss = agent.optimize_model()
        dt = time.time() - t0
        opt_times.append(dt)
        
        info = get_cpu_gpu_info()
        loss_str = f"{loss:.4f}" if loss else "N/A"
        print(f"  Batch {batch_idx+1}: {dt*1000:.2f}ms | Loss:{loss_str:>8} "
              f"| CPU:{info['cpu_percent']:5.1f}% | {info['gpu_info']}")
    
    opt_times = np.array(opt_times)
    print(f"\n📊 Optimization统计:")
    print(f"  平均耗时: {opt_times.mean()*1000:.2f}ms")
    print(f"  最大耗时: {opt_times.max()*1000:.2f}ms")
    
    if opt_times.max() > 0.5:
        print(f"  ❌ 检测到优化存在显著卡顿，可能与模型计算有关")
        return False
    else:
        print(f"  ✅ 优化性能正常")
        return True


def system_info():
    """打印系统信息"""
    print("\n" + "="*80)
    print("【系统信息】")
    print("="*80)
    print(f"  CPU核心数: {psutil.cpu_count()}")
    print(f"  CPU使用率: {psutil.cpu_percent(interval=0.1)}%")
    print(f"  内存总量: {psutil.virtual_memory().total / 1e9:.2f}GB")
    print(f"  内存使用: {psutil.virtual_memory().used / 1e9:.2f}GB ({psutil.virtual_memory().percent}%)")
    print(f"  CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f}GB")


if __name__ == '__main__':
    print("\n🔍 开始性能诊断...")
    system_info()
    
    reset_ok = diagnose_reset_time(num_resets=20)
    step_ok = diagnose_step_time(num_episodes=5, steps_per_ep=30)
    opt_ok = diagnose_optimization_time(num_batches=5)
    
    print("\n" + "="*80)
    print("【诊断总结】")
    print("="*80)
    
    if reset_ok and step_ok and opt_ok:
        print("✅ 所有性能指标正常，卡主可能与训练循环逻辑或评估有关")
    else:
        if not reset_ok:
            print("❌ Reset存在卡顿 → 修复已应用，重新运行train_gnn_router.py")
        if not step_ok:
            print("❌ Step执行卡顿 → 可能是环境模型或图计算问题")
        if not opt_ok:
            print("❌ 模型优化卡顿 → 可能是GPU内存不足或模型太大")
    
    print("\n建议:")
    print("  1. 如果CPU使用率始终低于50%，说明单线程瓶颈，代码可能有阻塞点")
    print("  2. 如果CPU使用率超过80%，说明性能接近上限，可减小batch_size或num_nodes")
    print("  3. 如果GPU显存频繁溢出，考虑减小hidden_dim或num_layers")
    print("="*80 + "\n")
