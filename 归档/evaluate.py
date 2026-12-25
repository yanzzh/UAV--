"""
评估脚本 - 测试训练好的模型
Evaluation Script for Trained Models
"""
# ========================================
# 【模块导入】
# ========================================
import os                               # 操作系统接口（文件路径、目录创建等）
import json                             # JSON解析（读取配置文件）
import numpy as np                      # 数值计算库（统计均值、方差等）
import torch                            # PyTorch深度学习框架（张量、模型推理）
from tabulate import tabulate          # 表格输出库（美化终端表格显示）
from datetime import datetime           # 时间戳（生成可视化输出目录）

# 自定义模块导入
from enhanced_routing_env import EnhancedRoutingEnv, ServiceClass  # 路由环境与业务类型枚举
from ddqn_per_agent import DoubleDQNAgent                         # 双DQN智能体（模型推理）
from visualize import RoutingVisualizer                           # 可视化工具（绘制路由路径）


# ========================================
# 【核心类：ModelEvaluator】
# ========================================
class ModelEvaluator:
    """模型评估器 - 负责加载模型并在多种场景下评估其性能"""
    
    def __init__(self, checkpoint_path, config_path=None, strict_realistic_eval=True):
        """
        初始化评估器
        
        Args:
            checkpoint_path: str - 模型检查点路径（如 './models/best_model.pth'）
            config_path: str - 配置文件路径，可选（如 './config.json'）
        """
        # ========== 配置管理 ==========
        # 保存检查点路径，供后续引用和输出
        self.checkpoint_path = checkpoint_path
        self.strict_realistic_eval = strict_realistic_eval
        
        # 配置优先级：外部config.json > 默认配置
        if config_path and os.path.exists(config_path):
            # 情形1：指定了config文件且文件存在 → 从JSON加载配置
            with open(config_path, 'r') as f:        # 打开JSON配置文件
                config = json.load(f)                 # 反序列化JSON为Python字典
                self.env_config = config['env_config']  # 提取环境配置子项
                # ServiceClass是枚举类型，需从字符串恢复为枚举对象
                self.env_config['service_class'] = ServiceClass[self.env_config['service_class']]
        else:
            # 情形2：未提供config或文件不存在 → 使用硬编码默认值
            self.env_config = {
                'num_nodes': 40,              # 网络中的节点数
                'area_size': 10000.0,         # 部署区域的大小（米）
                'comm_range': 2000.0,         # 两节点间的通信覆盖范围（米）
                'max_neighbors': 8,           # 每个节点的最大邻接数（动作空间）
                'neighbor_feature_dim': 15,   # 两跳前瞻增强状态
                'max_steps': 30,              # 每轮路由的最大交互步数（严格：不放宽）
                'node_speed_range': (10, 30), # 节点速度范围（米/秒，模拟移动性）
                'service_class': ServiceClass.REAL_TIME,  # 业务类型：实时服务
                'deadline': 350.0,            # 数据包传输时间限制（毫秒，严格条件）
            }

        if self.strict_realistic_eval:
            self.env_config['require_connected_topology'] = False
            self.env_config['enable_connected_topology_fallback'] = False
        
        # ========== 环境与智能体初始化 ==========
        # 创建环境实例（内部会提供状态和动作维度信息）
        self.env = EnhancedRoutingEnv(self.env_config)
        
        # Agent 配置：优先从实验config读取，避免与训练参数漂移
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
                agent_config = config.get('agent_config', {})
        else:
            agent_config = {
                'gamma': 0.995,
                'lr': 5e-5,
                'batch_size': 512,
                'memory_size': 200000,
                'target_update': None,
                'tau': 0.001,
                'eps_start': 1.0,
                'eps_end': 0.01,
                'eps_decay': 9000,
                'hidden_dim': 1024,
                'use_per': True,
                'use_dueling': True,
            }
        
        # 创建智能体实例并加载已训练的模型权重
        self.agent = DoubleDQNAgent(
            self.env.get_state_dim(),      # 获取状态空间维度（如52维）
            self.env.get_action_dim(),     # 获取动作空间维度（如5个动作）
            agent_config                   # 传入完整配置（包括 hidden_dim=1024）
        )
        self.agent.load(checkpoint_path)   # 从文件加载已训练的权重参数
        
        # ========== 初始化完成提示 ==========
        print(f"✓ 模型加载成功: {checkpoint_path}")  # 提示模型权重加载完成
        print(f"✓ 环境配置: {self.env_config['num_nodes']}节点, "
              f"业务类型: {self.env_config['service_class'].name}")  # 输出环境配置信息
        print(f"✓ 评估模式: {'严格真实随机拓扑' if self.strict_realistic_eval else '连通拓扑筛选模式'}")

    @staticmethod
    def _extract_topology_delta(before_stats, after_stats):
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
    
    def evaluate(self, num_episodes=100, verbose=True):
        """
        全面评估模型性能 - 核心评估函数
        
        Args:
            num_episodes: int - 测试轮数（默认100）
            verbose: bool - 是否详细输出进度（默认True）
            
        Returns:
            dict: 评估结果统计（包含成功率、延迟、跳数等指标）
        """
        # ========== 结果字典初始化 ==========
        # 存储每轮的原始数据和统计计数
        results = {
            'rewards': [],        # 每轮的累计奖励
            'delays': [],         # 每轮的传输延迟（毫秒）
            'hops': [],           # 每轮的跳数（经过节点数）
            'success': 0,         # 成功的轮数（送达+按时）
            'on_time': 0,         # 按时送达的轮数（delay <= deadline）
            'timeout': 0,         # 超时但送达的轮数（delay > deadline）
            'failed': 0,          # 失败的轮数（未送达）
            'paths': [],          # 每轮的路由路径（节点序列）
        }
        
        print(f"\n开始评估 ({num_episodes} 轮)...")  # 输出评估开始消息
        print("-" * 80)  # 分隔线
        topo_stats_before = self.env.get_topology_stats()

        # ========== 主评估循环 ==========
        for episode in range(num_episodes):  # 循环运行num_episodes轮评估
            # 环境重置并构造张量状态
            state_np = self.env.reset()      # 重置环境，获取初始状态（numpy数组）
            # 将numpy数组转换为PyTorch张量，并放在正确的设备上
            state = torch.tensor(
                state_np,                     # 转换numpy数组为PyTorch张量
                dtype=torch.float32,          # 32位浮点型（加快计算）
                device=self.agent.device      # 放在GPU/CPU（与模型一致）
            ).unsqueeze(0)                    # 添加batch维度：(52,) → (1, 52)

            total_reward = 0                  # 累计当前轮的奖励
            path = [self.env.current_node]    # 路径初始化：从源节点开始
            done = False                      # 是否完成标志

            # ========== 单轮多步交互 ==========
            for step in range(self.env_config['max_steps']):  # 最多交互max_steps步
                # 获取动作掩码用于屏蔽不可用动作（确保选择合法动作）
                mask = self.env.get_action_mask()  # 获取动作掩码（形状：[5]）
                # 评估阶段：关闭探索（training=False）→ 使用贪婪策略
                action = self.agent.select_action(
                    state,
                    mask,
                    training=False,
                    env=self.env,
                    step_count=self.env.step_count
                )
                # training=False 表示贪婪选择（选Q值最大的合法动作，无随机性）

                # 交互一步并统计奖励/路径
                next_state_np, reward, done, info = self.env.step(action.item())
                # action.item() 将张量转为Python标量（如0,1,2,3,4）
                # env.step 返回：下一状态、奖励、终止标志、信息字典

                total_reward += reward         # 累加奖励
                path.append(self.env.current_node)  # 记录当前访问的节点

                if done:                       # 若到达目标节点或超步数
                    break                      # 提前退出内层循环

                # 为下一步准备状态张量
                state = torch.tensor(
                    next_state_np,
                    dtype=torch.float32,
                    device=self.agent.device
                ).unsqueeze(0)                # 添加batch维度

            # ========== 轮级统计 ==========
            results['rewards'].append(total_reward)      # 保存累计奖励
            results['delays'].append(info.get('delay', 0))  # 保存延迟（无则默认0）
            results['hops'].append(info.get('hops', 0))     # 保存跳数（无则默认0）
            results['paths'].append(path)                   # 保存路由路径

            # 依据 reason 分类成功/失败与是否超时成功
            reason = info.get('reason', 'unknown')  # 获取轮级结束原因
            if reason == 'success':           # 按时送达
                results['success'] += 1       # 成功计数+1
                results['on_time'] += 1       # 按时计数+1
            elif reason == 'timeout_success': # 超时但送达
                results['success'] += 1       # 成功计数+1
                results['timeout'] += 1       # 超时计数+1
            else:                             # 其他情况（未送达）
                results['failed'] += 1        # 失败计数+1

            # 定期输出进度
            if verbose and (episode + 1) % 20 == 0:  # 每20轮输出一次
                print(f"进度: {episode + 1}/{num_episodes} | "
                      f"成功率: {results['success']/(episode+1):.2%}")  # 输出实时成功率
        
        print("-" * 80)  # 分隔线
        
        # ========== 后处理与输出 ==========
        stats = self._calculate_statistics(results, num_episodes)  # 计算统计指标
        stats['topology_stats'] = self._extract_topology_delta(topo_stats_before, self.env.get_topology_stats())
        self._print_results(stats)                                  # 打印美化结果
        return stats                                                # 返回统计字典
    
    def _calculate_statistics(self, results, num_episodes):
        """
        计算统计指标 - 将原始结果聚合为统计量
        
        Args:
            results: dict - 原始结果字典（包含列表数据）
            num_episodes: int - 总评估轮数
            
        Returns:
            dict - 统计指标字典（包含均值、方差、范围等）
        """
        # 聚合均值/方差/范围等指标，便于整体对比
        return {
            'num_episodes': num_episodes,  # 评估总轮数
            
            # ========== 成功率指标 ==========
            'success_rate': results['success'] / num_episodes,  # 成功率 = 成功轮数 / 总轮数
            'on_time_rate': results['on_time'] / num_episodes,  # 按时率 = 按时轮数 / 总轮数
            'timeout_rate': results['timeout'] / num_episodes,  # 超时率 = 超时轮数 / 总轮数
            'failure_rate': results['failed'] / num_episodes,   # 失败率 = 失败轮数 / 总轮数
            
            # ========== 奖励统计 ==========
            'avg_reward': np.mean(results['rewards']),          # 平均奖励
            'std_reward': np.std(results['rewards']),           # 奖励的标准差（越小越稳定）
            
            # ========== 延迟统计 ==========
            'avg_delay': np.mean(results['delays']),            # 平均延迟（毫秒）
            'std_delay': np.std(results['delays']),             # 延迟的标准差
            'min_delay': np.min(results['delays']) if results['delays'] else 0,  # 最小延迟
            'max_delay': np.max(results['delays']) if results['delays'] else 0,  # 最大延迟
            
            # ========== 跳数统计 ==========
            'avg_hops': np.mean(results['hops']),               # 平均跳数（越少越好）
            'std_hops': np.std(results['hops']),                # 跳数的标准差
            'min_hops': np.min(results['hops']) if results['hops'] else 0,  # 最少跳数
            'max_hops': np.max(results['hops']) if results['hops'] else 0,  # 最多跳数
        }
    
    def _print_results(self, stats):
        """
        美化输出评估结果 - 使用表格形式展示统计结果
        
        Args:
            stats: dict - 统计指标字典
        """
        # ========== 标题与分隔线 ==========
        print("\n" + "="*80)              # 打印80个=号分隔线
        print(" " * 30 + "评估结果")      # 打印标题（居中）
        print("="*80)
        
        # ========== 第1部分：基本信息 ==========
        print(f"\n【基本信息】")
        print(f"  测试轮数: {stats['num_episodes']}")              # 显示总评估轮数
        print(f"  业务类型: {self.env_config['service_class'].name}")  # 显示业务类型名
        print(f"  时间限制: {self.env_config['deadline']} ms")    # 显示deadline（毫秒）
        
        # ========== 第2部分：成功率指标 ==========
        print(f"\n【成功率指标】")
        # 使用 tabulate 输出表格，更直观易读
        table_data = [
            ["总成功率", f"{stats['success_rate']:.2%}"],        # 格式：百分比，保留2位小数
            ["按时到达率", f"{stats['on_time_rate']:.2%}"],      # 未超时的成功率
            ["超时到达率", f"{stats['timeout_rate']:.2%}"],      # 超时但送达的比例
            ["失败率", f"{stats['failure_rate']:.2%}"],          # 未送达的比例
        ]
        print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))
        # tablefmt="grid" 输出带边框的网格表格
        
        # ========== 第3部分：性能指标 ==========
        print(f"\n【性能指标】")
        table_data = [
            ["平均奖励", f"{stats['avg_reward']:.2f} ± {stats['std_reward']:.2f}"],
            # ± 表示均值±标准差，方便判断波动
            ["平均延迟", f"{stats['avg_delay']:.2f} ± {stats['std_delay']:.2f} ms"],
            ["延迟范围", f"{stats['min_delay']:.2f} ~ {stats['max_delay']:.2f} ms"],
            ["平均跳数", f"{stats['avg_hops']:.2f} ± {stats['std_hops']:.2f}"],
            ["跳数范围", f"{stats['min_hops']:.0f} ~ {stats['max_hops']:.0f}"],  # .0f 不显示小数
        ]
        print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))

        # ========== 第4部分：拓扑初始化统计 ==========
        topology_stats = stats.get('topology_stats')
        if topology_stats:
            print(f"\n【拓扑初始化统计】")
            table_data = [
                ["单次随机可达率", f"{topology_stats['single_shot_connectivity_rate']:.2%}"],
                ["重试后可达率", f"{topology_stats['retry_connected_rate']:.2%}"],
                ["平均初始化尝试次数", f"{topology_stats['avg_init_attempts']:.2f}"],
                ["保底触发率", f"{topology_stats['fallback_rate']:.2%}"],
                ["强保底触发率", f"{topology_stats['fallback_compact_rate']:.2%}"],
            ]
            print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))
        
        # ========== 结束分隔线 ==========
        print("\n" + "="*80 + "\n")  # 结束分隔线
    
    def evaluate_multi_service(self, num_episodes_per_class=50):
        """
        评估不同业务类型下的性能 - 进行多业务类型对比
        
        Args:
            num_episodes_per_class: int - 每种业务类型的评估轮数（默认50）
            
        Returns:
            dict - 各业务类型的评估结果字典
        """
        # ========== 标题与分隔线 ==========
        print("\n" + "="*80)
        print(" " * 25 + "多业务类型评估")
        print("="*80)
        
        # ========== 业务类型与时限映射 ==========
        service_classes = [
            ServiceClass.EMERGENCY,  # 紧急服务（时延最敏感）
            ServiceClass.REAL_TIME,  # 实时服务
            ServiceClass.NORMAL,     # 普通服务
            ServiceClass.BACKGROUND  # 后台服务（时延最宽松）
        ]
        
        # 对应不同业务的时限设置（示例参数）
        deadlines = [300, 500, 1000, 2000]  # 紧急: 300ms, 实时: 500ms, 普通: 1000ms, 后台: 2000ms
        
        all_results = {}  # 存储每种业务的评估结果
        
        # ========== 遍历各业务类型 ==========
        for service_class, deadline in zip(service_classes, deadlines):
            # zip() 按顺序配对：(EMERGENCY, 300), (REAL_TIME, 500), ...
            
            print(f"\n测试业务类型: {service_class.name} (Deadline: {deadline}ms)")
            
            # 更新环境配置为当前业务类型
            self.env.service_class = service_class  # 设置环境使用的业务类型
            self.env.deadline = deadline            # 设置环境使用的时间限制
            
            # 执行评估
            stats = self.evaluate(num_episodes_per_class, verbose=False)
            # verbose=False 不打印每轮进度，使输出更简洁
            
            all_results[service_class.name] = stats  # 保存该业务类型的结果
        
        # ========== 汇总对比输出 ==========
        self._print_multi_service_comparison(all_results)  # 汇总打印对比表格
        
        return all_results  # 返回所有业务的评估结果
    
    def _print_multi_service_comparison(self, all_results):
        """
        打印多业务类型对比结果 - 用表格形式对比各业务性能
        
        Args:
            all_results: dict - 各业务类型的评估结果字典
        """
        # ========== 标题与分隔线 ==========
        print("\n" + "="*80)
        print(" " * 28 + "对比结果")
        print("="*80 + "\n")
        
        # ========== 准备表格数据 ==========
        headers = ["业务类型", "成功率", "按时率", "平均延迟(ms)", "平均跳数"]
        table_data = []  # 表格数据（列表）
        
        # ========== 逐业务填充表格行 ==========
        for service_name, stats in all_results.items():  # 遍历字典
            table_data.append([
                service_name,                              # 列1：业务类型名
                f"{stats['success_rate']:.2%}",            # 列2：成功率
                f"{stats['on_time_rate']:.2%}",            # 列3：按时率
                f"{stats['avg_delay']:.2f}",               # 列4：平均延迟
                f"{stats['avg_hops']:.2f}"                 # 列5：平均跳数
            ])
        
        # ========== 输出表格 ==========
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        print("\n" + "="*80 + "\n")
    
    def compare_checkpoints(self, checkpoint_paths, num_episodes=100):
        """
        批量对比多个检查点 - 一次性评估多个模型并生成对比表格
        
        Args:
            checkpoint_paths: dict - 检查点字典，格式 {"模型名": "路径"}
            num_episodes: int - 每个模型的评估轮数
            
        Returns:
            dict - 所有模型的统计结果字典
        """
        all_stats = {}
        
        print("\n" + "="*80)
        print(" " * 25 + "批量模型对比评估")
        print("="*80)
        print(f"\n将评估 {len(checkpoint_paths)} 个检查点，每个评估 {num_episodes} 轮\n")
        
        # 遍历每个检查点
        for idx, (name, path) in enumerate(checkpoint_paths.items(), 1):
            print(f"\n{'='*80}")
            print(f"[{idx}/{len(checkpoint_paths)}] 正在评估: {name}")
            print(f"检查点路径: {path}")
            print('='*80)
            
            # 加载模型
            self.agent.load(path)
            
            # 评估并收集统计
            stats = self.evaluate(num_episodes=num_episodes, verbose=False)
            stats['checkpoint_name'] = name
            stats['checkpoint_path'] = path
            all_stats[name] = stats
            
            # 简要输出本次结果
            print(f"✓ {name} 评估完成 | 成功率: {stats['success_rate']:.2%} | "
                  f"平均延迟: {stats['avg_delay']:.2f}ms | 平均跳数: {stats['avg_hops']:.2f}")
        
        # 生成对比表格
        self._print_comparison_table(all_stats)
        
        return all_stats
    
    def _print_comparison_table(self, all_stats):
        """
        打印模型对比表格
        
        Args:
            all_stats: dict - 所有模型的统计结果
        """
        print("\n" + "="*80)
        print(" " * 30 + "模型对比表")
        print("="*80 + "\n")
        
        # 准备表格数据
        headers = ["模型名称", "成功率", "按时率", "平均延迟(ms)", "平均跳数", "平均奖励"]
        table_data = []
        
        for name, stats in all_stats.items():
            table_data.append([
                name,
                f"{stats['success_rate']:.2%}",
                f"{stats['on_time_rate']:.2%}",
                f"{stats['avg_delay']:.2f}±{stats['std_delay']:.2f}",
                f"{stats['avg_hops']:.2f}±{stats['std_hops']:.2f}",
                f"{stats['avg_reward']:.2f}",
            ])
        
        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        
        # 找出最优模型
        best_success = max(all_stats.items(), key=lambda x: x[1]['success_rate'])
        best_delay = min(all_stats.items(), key=lambda x: x[1]['avg_delay'])
        best_hops = min(all_stats.items(), key=lambda x: x[1]['avg_hops'])
        
        print(f"\n【最优模型】")
        print(f"  🏆 最高成功率: {best_success[0]} ({best_success[1]['success_rate']:.2%})")
        print(f"  ⚡ 最低延迟:   {best_delay[0]} ({best_delay[1]['avg_delay']:.2f}ms)")
        print(f"  🎯 最少跳数:   {best_hops[0]} ({best_hops[1]['avg_hops']:.2f})")
        print("\n" + "="*80 + "\n")
    
    def visualize_sample_paths(self, num_samples=3, save_dir=None):
        """
        可视化示例路径 - 生成若干条示例路由路径的可视化
        
        Args:
            num_samples: int - 示例路径数量（默认3）
            save_dir: str - 保存目录，若None则仅显示不保存（默认None）
        """
        # 使用可视化器生成若干条示例轨迹（可选择保存到目录）
        visualizer = RoutingVisualizer(self.env, self.agent)
        # 创建可视化器实例，注入环境与智能体
        
        # ========== 生成多条示例 ==========
        for i in range(num_samples):  # 生成num_samples条示例路径
            print(f"\n示例 {i+1}/{num_samples}")
            
            if save_dir:                              # 若指定了保存目录
                os.makedirs(save_dir, exist_ok=True)  # 创建目录（已存在则不报错）
                sample_dir = f"{save_dir}/sample_{i+1}"  # 为本示例创建子目录
                os.makedirs(sample_dir, exist_ok=True)
                visualizer.test_and_visualize(sample_dir)  # 绘图并保存到子目录
            else:                                     # 若未指定保存目录
                visualizer.test_and_visualize()       # 仅显示绘图（不保存）


# ========================================
# 【主程序入口】
# ========================================
if __name__ == "__main__":
    import argparse
    
    # ========================================
    # 【快速配置区】在此修改默认检查点路径和评估参数
    # ========================================
    # 提示：取消注释想要评估的模型，其他的注释掉
    # best_model: 训练过程中成功率最高的模型（可能较早保存）
    # final_model: 训练结束时的最终模型（训练轮数最多）
    # episode_xxxx: 特定轮数的检查点（后期模型可能更稳定）
    
    EXPERIMENT_DIR = os.path.join(os.path.dirname(__file__), "experiments", "ts_routing_20260309_115930")  # 实验目录（与脚本同目录）
    
    # ===== 模式选择 =====
    ENABLE_COMPARE_MODE = False  # 【重要】True=批量对比模式，False=单模型评估
    
    # ===== 单模型评估：选择要评估的检查点（仅在ENABLE_COMPARE_MODE=False时生效）=====
    DEFAULT_CHECKPOINT = f"{EXPERIMENT_DIR}/checkpoints/final_model.pth"   # 最终模型（推荐对比）

    
    # ===== 批量对比：要对比的所有检查点（仅在ENABLE_COMPARE_MODE=True时生效）=====
    CHECKPOINTS_TO_COMPARE = {
        "Best Model": f"{EXPERIMENT_DIR}/checkpoints/best_model.pth",
        "Final Model": f"{EXPERIMENT_DIR}/checkpoints/final_model.pth",
        "Episode 1900": f"{EXPERIMENT_DIR}/checkpoints/episode_1900.pth",
        "Episode 1700": f"{EXPERIMENT_DIR}/checkpoints/episode_1700.pth",
        "Episode 1500": f"{EXPERIMENT_DIR}/checkpoints/episode_1500.pth",
        # 可以继续添加更多检查点...
    }
    
    DEFAULT_CONFIG = f"{EXPERIMENT_DIR}/config.json"  # 默认配置文件（与实验一致）
    DEFAULT_EPISODES = 100          # 默认评估轮数（建议至少100轮以获得稳定统计）
    ENABLE_MULTI_SERVICE = False    # 是否默认启用多业务评估
    ENABLE_VISUALIZE = True         # 是否默认启用可视化
    DEFAULT_SAVE_DIR = os.path.join(
        os.path.dirname(__file__),
        "runs",
        "visualize",
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )                                # 默认保存目录（每次运行自动创建带时间戳目录）
    # ========================================
    
    # ========== 命令行参数定义 ==========
    # 创建命令行解析器：支持传入模型检查点、配置与评估选项
    parser = argparse.ArgumentParser(description="评估训练好的路由模型")
    
    # 参数1：检查点路径
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                       help="模型检查点路径(不提供则使用DEFAULT_CHECKPOINT)")
    # type=str：接受字符串；default使用上面定义的DEFAULT_CHECKPOINT；help：帮助文本
    
    # 参数2：配置文件
    parser.add_argument("--config", type=str, default=DEFAULT_CONFIG,
                       help="配置文件路径")
    
    # 参数3：评估轮数
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES,
                       help="测试轮数")
    # type=int：转为整数；default使用上面定义的DEFAULT_EPISODES
    
    # 参数4：多业务评估开关
    parser.add_argument("--multi-service", action="store_true", 
                       default=ENABLE_MULTI_SERVICE,
                       help="是否测试多业务类型")
    # action="store_true"：若指定该参数，值为True；default使用上面定义的ENABLE_MULTI_SERVICE
    
    # 参数5：可视化开关
    parser.add_argument("--visualize", action="store_true",
                       default=ENABLE_VISUALIZE,
                       help="是否可视化示例路径")
    
    # 参数6：保存目录
    parser.add_argument("--save-dir", type=str, default=DEFAULT_SAVE_DIR,
                       help="可视化结果保存目录")

    # 参数7：是否使用旧版“筛连通拓扑”评估逻辑
    parser.add_argument("--legacy-connected-eval", action="store_true",
                       default=False,
                       help="使用旧评估逻辑：反复重采样直到连通，并允许保底拓扑")
    
    # ========== 解析命令行参数 ==========
    args = parser.parse_args()  # 解析命令行参数，返回Namespace对象
    # 之后通过 args.checkpoint、args.episodes 等访问参数值
    
    # ========== 自动发现检查点逻辑 ==========
    # 若未提供checkpoint，尝试自动发现最新的检查点（在工作区/experiments目录）
    def _find_latest_checkpoint(base_dir: str):
        """
        自动查找最新的模型检查点
        
        Args:
            base_dir: str - 搜索的基目录（脚本所在目录）
            
        Returns:
            str - 找到的检查点路径，若未找到返回None
            
        逻辑说明：
        - 搜索目录：experiments/ 和 脚本所在目录
        - 优先级：best_model.pth > final_model.pth > 其他
        - 同优先级时：选择修改时间最晚的文件
        """
        search_roots = [
            os.path.join(base_dir, "experiments"),  # 搜索路径1：experiments/
            base_dir,                                # 搜索路径2：脚本所在目录
        ]
        candidates = []  # 候选项列表：(优先级, 修改时间, 路径)
        
        # ========== 递归遍历目录树 ==========
        for root in search_roots:
            if not os.path.isdir(root):  # 跳过不存在的目录
                continue
            for dirpath, _, filenames in os.walk(root):
                for fname in filenames:
                    if not fname.endswith(".pth"):  # 只关注.pth文件
                        continue
                    path = os.path.join(dirpath, fname)
                    
                    # 设定优先级：best > final > 其他
                    if fname == "best_model.pth":
                        pr = 3  # 优先级最高（最好的模型）
                    elif fname == "final_model.pth":
                        pr = 2  # 优先级中等（最终训练模型）
                    else:
                        pr = 1  # 优先级最低（中间检查点）
                    
                    try:
                        mtime = os.path.getmtime(path)  # 获取文件修改时间（时间戳）
                    except OSError:
                        mtime = 0  # 无法获取则设为0
                    
                    candidates.append((pr, mtime, path))  # 加入候选列表
        
        if not candidates:  # 无候选项
            return None
        
        # 按(优先级, 修改时间)降序排序，取第一个
        # reverse=True 表示降序（优先级高的、修改时间晚的排在前面）
        candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return candidates[0][2]  # 返回路径
    
    # ========== 获取检查点路径 ==========
    checkpoint_path = args.checkpoint  # 获取参数值
    if not checkpoint_path:            # 若未指定
        workspace_dir = os.path.dirname(__file__)  # 获取脚本所在目录
        auto_ckpt = _find_latest_checkpoint(workspace_dir)  # 自动查找
        
        if auto_ckpt:  # 找到了
            print(f"未指定 --checkpoint，自动使用: {auto_ckpt}")
            checkpoint_path = auto_ckpt
        else:  # 未找到
            print("错误: 未指定 --checkpoint，且未在工作区中找到任何 .pth 模型文件。\n"
                  "请先运行训练脚本生成检查点，或手动提供路径。示例: \n"
                  "  python -u UAV_Framework/train.py \n"
                  "  python -u UAV_Framework/evaluate.py --checkpoint ./experiments/<exp>/checkpoints/best_model.pth")
            import sys
            sys.exit(2)  # 退出程序（错误代码2）
    
    # ========== 主程序流程 ==========
    # 判断运行模式：批量对比 vs 单模型评估
    if ENABLE_COMPARE_MODE:
        # 【批量对比模式】一次性评估多个检查点
        print(f"\n运行模式: 批量对比 ({len(CHECKPOINTS_TO_COMPARE)} 个模型)")
        
        # 验证所有检查点存在
        missing = [name for name, path in CHECKPOINTS_TO_COMPARE.items() if not os.path.exists(path)]
        if missing:
            print(f"⚠️  警告：以下检查点不存在，将跳过：")
            for name in missing:
                print(f"  - {name}: {CHECKPOINTS_TO_COMPARE[name]}")
            # 过滤掉不存在的检查点
            valid_checkpoints = {k: v for k, v in CHECKPOINTS_TO_COMPARE.items() 
                                if os.path.exists(v)}
        else:
            valid_checkpoints = CHECKPOINTS_TO_COMPARE
        
        if not valid_checkpoints:
            print("❌ 错误：没有有效的检查点可评估")
            import sys
            sys.exit(1)
        
        # 使用第一个有效检查点初始化evaluator
        first_checkpoint = list(valid_checkpoints.values())[0]
        evaluator = ModelEvaluator(
            first_checkpoint,
            args.config,
            strict_realistic_eval=not args.legacy_connected_eval,
        )
        
        # 批量对比
        evaluator.compare_checkpoints(valid_checkpoints, num_episodes=args.episodes)
        
    else:
        # 【单模型评估模式】传统流程
        print(f"\n运行模式: 单模型评估")
        checkpoint_path = args.checkpoint  # 获取参数值
        if not checkpoint_path:            # 若未指定
            workspace_dir = os.path.dirname(__file__)  # 获取脚本所在目录
            auto_ckpt = _find_latest_checkpoint(workspace_dir)  # 自动查找
            
            if auto_ckpt:  # 找到了
                print(f"未指定 --checkpoint，自动使用: {auto_ckpt}")
                checkpoint_path = auto_ckpt
            else:  # 未找到
                print("错误: 未指定 --checkpoint，且未在工作区中找到任何 .pth 模型文件。\n"
                      "请先运行训练脚本生成检查点，或手动提供路径。示例: \n"
                      "  python -u UAV_Framework/train.py \n"
                      "  python -u UAV_Framework/evaluate.py --checkpoint ./experiments/<exp>/checkpoints/best_model.pth")
                import sys
                sys.exit(2)  # 退出程序（错误代码2）
        
        # 创建评估器实例，自动加载模型与环境
        evaluator = ModelEvaluator(
            checkpoint_path,
            args.config,
            strict_realistic_eval=not args.legacy_connected_eval,
        )
        
        # 执行单业务评估 - 按指定轮数运行评估
        evaluator.evaluate(args.episodes)  # 运行单业务评估，轮数由args.episodes指定
        
        # 可选：多业务评估 - 在4种业务类型下进行对比
        if args.multi_service:  # 若命令行指定了--multi-service
            evaluator.evaluate_multi_service()  # 评估4种业务类型（紧急/实时/普通/后台）
        
        # 可选：可视化示例路径
        if args.visualize:  # 若命令行指定了--visualize
            if args.save_dir:
                print(f"\n可视化输出目录: {args.save_dir}")
            evaluator.visualize_sample_paths(save_dir=args.save_dir)
            # 生成示例路径可视化，可选保存到指定目录
