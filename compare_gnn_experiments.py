"""
TS-GNN-Router 与基准算法对比脚本。

这个文件是“论文对比工具箱”，不是训练主线。

它包含三类实验：
    1. baseline：TS-GNN 与 Random/Greedy/Dijkstra/Energy/AODV-like 等传统基线对比；
    2. core：Dijkstra、TS-GNN 单路径、MP-TS-GNN 多路径并发三方核心对比；
    3. sweep：改变 UAV 速度或背景负载，观察成功率/时延变化。

此外还包含 FRER 流级对比：
    TS_GNN_ROUTER        ：只用第一阶段单路径路由；
    MP_TS_GNN_ROUTER     ：先扩展多路径再做复制；
    SOURCE_DYNAMIC_FRER  ：源端直接复制；
    LOCAL_RISK_FRER      ：当前主线，局部风险触发复制。
"""
import argparse
import copy
import json
import os
import textwrap
from datetime import datetime
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from tabulate import tabulate

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from stage1_routing.baseline_routing import BaselineRoutingAgent, BaselineType
from common.flow import generate_flows
from stage2_frer.frer_manager import FRERManager
from stage2_frer.frer_packet_simulator import FRERPacketSimulator
from stage2_frer.dynamic_frer_simulator import simulate_dynamic_frer, simulate_local_frer
from stage2_frer.scheduler import SlotScheduler
from stage1_routing.ts_gnn_router import TSGNNRouterAgent
from stage2_frer.mp_gnn_router import MultiPathGNNRouter
from visualize import plot_parameter_sweep_curves

# 解决中文标题/标签乱码
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


# =========================
# 统一配置区：只改这里即可
# 1. 如果你有明确实验目录，就改 EXPERIMENT_DIR
# 2. 如果不改或目录不存在，会自动回退到最新实验目录
# 3. CHECKPOINT_NAME 可切换 best_model.pth / final_model.pth / checkpoint_xxx.pth
# =========================
EXPERIMENT_DIR = r"e:\python\pytorch_learn\UAV_Framework_10km copy\experiments\ts_gnn_router_20260624_182108"
CHECKPOINT_NAME = 'final_model.pth'
ENABLE_MULTI_PATH_COMPARE = True
MULTI_PATH_BEAM_WIDTH = 3
MULTI_PATH_TOPK_PATHS = 5
MULTI_PATH_REPLICATION_DEGREE = 2
MULTI_PATH_STRATEGY = 'concurrent'


def resolve_experiment_dir(script_dir: str, configured_dir: Optional[str], prefix: str = 'ts_gnn_router_') -> Optional[str]:
    """解析实验目录。

    如果配置的 EXPERIMENT_DIR 存在，就优先用它；
    否则自动回退到当前项目 experiments 下最新的 ts_gnn_router_* 目录。
    """
    if configured_dir and os.path.isdir(configured_dir):
        return configured_dir
    return find_latest_experiment(script_dir, prefix=prefix)


def find_latest_experiment(script_dir: str, prefix: str = 'ts_gnn_router_') -> Optional[str]:
    """查找最新训练实验目录。"""
    experiments_dir = os.path.join(script_dir, 'experiments')
    if not os.path.exists(experiments_dir):
        return None

    candidates = [
        name for name in os.listdir(experiments_dir)
        if name.startswith(prefix) and os.path.isdir(os.path.join(experiments_dir, name))
    ]
    if not candidates:
        return None
    return os.path.join(experiments_dir, sorted(candidates)[-1])


class GNNExperimentComparator:
    """对比实验管理器。

    一个对象里同时持有环境、已训练 TS-GNN agent、多路径推理器、
    FRER 管理器和时隙调度器。后续 compare_xxx 函数都通过它运行。
    """

    def __init__(self, checkpoint_path: str, config_path: Optional[str] = None,
                 output_file: Optional[str] = None,
                 enable_multi_path_compare: bool = ENABLE_MULTI_PATH_COMPARE,
                 beam_width: int = MULTI_PATH_BEAM_WIDTH,
                 topk_paths: int = MULTI_PATH_TOPK_PATHS,
                 replication_degree: int = MULTI_PATH_REPLICATION_DEGREE,
                 mp_strategy: str = MULTI_PATH_STRATEGY,
                 enable_frer_flow_compare: bool = True,
                 frer_flow_count: int = 3):
        self.checkpoint_path = checkpoint_path
        self.output_file = output_file
        self.output_buffer = []
        self.enable_multi_path_compare = bool(enable_multi_path_compare)
        self.beam_width = max(1, int(beam_width))
        self.topk_paths = max(1, int(topk_paths))
        self.replication_degree = max(1, int(replication_degree))
        self.mp_strategy = str(mp_strategy).lower()
        self.enable_frer_flow_compare = bool(enable_frer_flow_compare)
        self.frer_flow_count = max(1, int(frer_flow_count))

        if config_path and os.path.exists(config_path):
            # 优先读取训练时保存的 config.json，确保评估环境和训练环境一致。
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            self.env_config = config['env_config']
            self.env_config['service_class'] = ServiceClass[self.env_config['service_class']]
            self.agent_config = config.get('agent_config', {})
        else:
            # 没有 config 时使用兜底配置，一般只用于临时调试。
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
            }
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

        self.env = EnhancedRoutingEnv(self.env_config)
        self.gnn_agent = TSGNNRouterAgent(self.agent_config)
        self.gnn_agent.load(checkpoint_path)
        self.multi_path_router = MultiPathGNNRouter(
            beam_width=self.beam_width,
            topk_paths=self.topk_paths,
            max_steps=self.env.max_steps,
        )
        self.frer_manager = FRERManager()
        self.slot_scheduler = SlotScheduler()

        msg = f"✓ GNN环境加载成功: {self.env_config['num_nodes']}节点, 业务类型: {self.env_config['service_class'].name}"
        print(msg)
        self._log(msg)

    def _spawn_runtime(self, env_config: Optional[Dict] = None):
        """按给定环境配置重建一次运行时，便于参数扫图时保持独立对比。"""
        runtime_env_config = copy.deepcopy(env_config or self.env_config)
        env = EnhancedRoutingEnv(runtime_env_config)
        gnn_agent = TSGNNRouterAgent(self.agent_config)
        gnn_agent.load(self.checkpoint_path)
        mp_router = MultiPathGNNRouter(
            beam_width=self.beam_width,
            topk_paths=self.topk_paths,
            max_steps=env.max_steps,
        )
        baseline_agent = BaselineRoutingAgent(BaselineType.SHORTEST_HOP.value, env)
        return env, gnn_agent, mp_router, baseline_agent

    def _evaluate_single_episode(self, env: EnhancedRoutingEnv, gnn_agent: TSGNNRouterAgent,
                                 mp_router: MultiPathGNNRouter,
                                 baseline_agent: Optional[BaselineRoutingAgent],
                                 algorithm_name: str) -> Dict[str, object]:
        """在同一个环境快照上评估单个算法，保证横向比较公平。"""
        algorithm_name = algorithm_name.upper()

        if algorithm_name == 'MP_TS_GNN_ROUTER':
            # 多路径方法不是重新训练一个多输出模型，而是在推理阶段用 TS-GNN Q 值扩展候选路径。
            mp_result = mp_router.evaluate_multi_path_replication(
                env,
                gnn_agent,
                replication_degree=self.replication_degree,
                strategy=self.mp_strategy,
            )
            info = mp_result['info']
            return {
                'total_reward': float(mp_result['total_reward']),
                'info': info,
                'path': mp_result['path'],
                'candidate_count': int(mp_result.get('candidate_count', 0)),
                'best_path_score': float(mp_result.get('best_path_score', 0.0)),
            }

        obs = self._get_obs(env)
        total_reward = 0.0
        path = [env.current_node]
        info = {'reason': 'unknown', 'delay': 0.0, 'hops': 0.0, 'link_quality': 0.0}

        for _ in range(env.max_steps):
            if algorithm_name == 'TS_GNN_ROUTER':
                # TS-GNN 单路径：每一步选 Q 值最高的下一跳。
                action = gnn_agent.select_action(obs, training=False)
            elif algorithm_name == 'DIJKSTRA':
                # Dijkstra/Shortest-hop 基线通过 baseline_agent 按当前 action mask 选动作。
                mask = env.get_action_mask()
                action = baseline_agent.select_action(None, mask, training=False)
            else:
                raise ValueError(f'不支持的算法: {algorithm_name}')

            _, reward, done, info = env.step(action, return_state=False)
            total_reward += reward
            path.append(env.current_node)

            if done:
                break
            obs = self._get_obs(env)

        return {
            'total_reward': float(total_reward),
            'info': info,
            'path': path,
            'candidate_count': 1,
            'best_path_score': 0.0,
        }

    def _route_single_flow(self, env: EnhancedRoutingEnv, agent: TSGNNRouterAgent, flow) -> Dict[str, object]:
        """为一条 Flow 单独运行 TS-GNN 路由。

        这个函数用于 FRER 流级对比中的“无复制 TS-GNN”基线。
        它会把 env 的 source/destination/deadline 临时改成当前 flow 的属性。
        """
        env.reset()
        env.source = int(flow.source)
        env.destination = int(flow.destination)
        env.current_node = int(flow.source)
        env.deadline = float(flow.deadline)
        env.config['deadline'] = float(flow.deadline)

        obs = self._get_obs(env)
        total_reward = 0.0
        path = [env.current_node]
        info = {'reason': 'unknown', 'delay': 0.0, 'hops': 0.0, 'link_quality': 0.0}

        for _ in range(env.max_steps):
            action = agent.select_action(obs, training=False)
            _, reward, done, info = env.step(action, return_state=False)
            total_reward += reward
            path.append(env.current_node)
            if done:
                break
            obs = self._get_obs(env)

        return {
            'total_reward': float(total_reward),
            'info': info,
            'path': path,
        }

    def _evaluate_frer_flow_algorithm(self,
                                      env: EnhancedRoutingEnv,
                                      gnn_agent: TSGNNRouterAgent,
                                      mp_router: MultiPathGNNRouter,
                                      algorithm_name: str,
                                      episode_seed: int = 0) -> Dict[str, float]:
        """评估一个算法在多条业务流上的 FRER/调度指标。

        这里把 Flow、FRER、Scheduler 串起来：
            生成业务流；
            执行单路径/多路径/源端FRER/局部FRER；
            统计 PDR、DSR、资源利用率、去重率、副本失败率等。
        """
        flows = generate_flows(
            num_flows=self.frer_flow_count,
            num_nodes=env.num_nodes,
            source=env.source,
            destination=env.destination,
            seed=episode_seed,
        )

        self.frer_manager.reset_received_packets()
        route_delays: Dict[int, float] = {}
        queue_delays: Dict[int, float] = {}
        reliability_values = []
        slot_cost_values = []
        replicated_flow_count = 0
        accepted_packets = 0
        duplicate_packets = 0
        redundant_copy_budget = 0
        success_flow_count = 0
        flow_paths = []
        candidate_counts = []
        copy_failure_rates = []

        for flow in flows:
            if algorithm_name == 'TS_GNN_ROUTER':
                # 单路径基线：不复制，成功到达就算一个 accepted packet。
                routed = self._route_single_flow(env, gnn_agent, flow)
                path = routed['path']
                info = routed['info']
                route_delays[flow.flow_id] = float(info.get('delay', flow.deadline))
                slot_cost_values.append(float(max(len(path) - 1, 0)))
                reliability_values.append(self.frer_manager.estimate_path_reliability(env, path))
                flow_paths.append(path)
                queue_delays[flow.flow_id] = 0.0
                if info.get('reason') in ['success', 'timeout_success']:
                    success_flow_count += 1
                    accepted_packets += 1
                continue

            if algorithm_name in {'SOURCE_DYNAMIC_FRER', 'LOCAL_RISK_FRER'}:
                # 动态 FRER：源端复制或局部风险触发复制，均调用 dynamic_frer_simulator。
                if algorithm_name == 'SOURCE_DYNAMIC_FRER':
                    decision, simulation, _ = simulate_dynamic_frer(
                        env,
                        gnn_agent,
                        flow,
                        seed=episode_seed * 1000 + flow.flow_id,
                        enable_random_loss=True,
                        loop_policy="soft",
                    )
                else:
                    decision, simulation, _ = simulate_local_frer(
                        env,
                        gnn_agent,
                        flow,
                        seed=episode_seed * 1000 + flow.flow_id,
                        enable_random_loss=True,
                        loop_policy="soft",
                    )

                reliability_values.append(float(decision.reliability_estimate))
                slot_cost_values.append(float(decision.resource_cost_slots))
                replicated_flow_count += int(decision.should_replicate)
                success_flow_count += int(simulation.delivered)
                accepted_packets += simulation.accepted_packets
                duplicate_packets += simulation.duplicate_packets
                redundant_copy_budget += simulation.redundant_copy_budget
                copy_failure_rates.append(simulation.copy_failure_rate)

                primary_path = decision.primary_path
                if primary_path is not None:
                    flow_paths.append(list(primary_path.path_nodes))
                    route_delays[flow.flow_id] = float(primary_path.total_delay)
                else:
                    flow_paths.append([flow.source])
                    route_delays[flow.flow_id] = float(flow.deadline)
                queue_delays[flow.flow_id] = 0.0
                candidate_counts.append(0.0)
                continue

            # MP_TS_GNN_ROUTER：先规划完整候选路径集合，再做路径级 FRER 决策。
            decision = mp_router.plan_flow_frer(env, gnn_agent, flow)
            candidate_counts.append(float(decision.metadata.get('candidate_count', 0)))
            reliability_values.append(float(decision.reliability_estimate))
            slot_cost_values.append(float(decision.resource_cost_slots))
            flow_paths.append(list(decision.primary_path.path_nodes) if decision.primary_path is not None else [flow.source])

            if decision.should_replicate:
                replicated_flow_count += 1

            if decision.primary_path is not None:
                packet_id = f"{algorithm_name}-{episode_seed}-{flow.flow_id}"
                simulation = FRERPacketSimulator(seed=episode_seed * 1000 + flow.flow_id).simulate_decision(
                    env,
                    decision,
                    packet_id=packet_id,
                    enable_random_loss=True,
                )
                success_flow_count += int(simulation.delivered)
                accepted_packets += simulation.accepted_packets
                duplicate_packets += simulation.duplicate_packets
                redundant_copy_budget += simulation.redundant_copy_budget
                copy_failure_rates.append(simulation.copy_failure_rate)
                route_delays[flow.flow_id] = float(decision.primary_path.total_delay)
            else:
                route_delays[flow.flow_id] = float(flow.deadline)

            queue_delays[flow.flow_id] = 0.0

        # 所有算法最后统一进入时隙调度器，统计 DSR/RU/等待时延。
        scheduled_results, schedule_metrics = self.slot_scheduler.schedule_flows(
            flows,
            route_delays=route_delays,
            queue_delays=queue_delays,
        )

        return {
            'flow_count': len(flows),
            'success_flow_count': success_flow_count,
            'replicated_flow_count': replicated_flow_count,
            'avg_reliability': float(np.mean(reliability_values)) if reliability_values else 0.0,
            'avg_slot_cost': float(np.mean(slot_cost_values)) if slot_cost_values else 0.0,
            'deadline_satisfaction_ratio': float(schedule_metrics['deadline_satisfaction_ratio']),
            'packet_delivery_ratio': accepted_packets / max(len(flows), 1),
            'resource_utilization': float(schedule_metrics['resource_utilization']),
            'duplicate_elimination_rate': duplicate_packets / max(redundant_copy_budget, 1),
            'deadline_feasible_rate': sum(int(item.feasible) for item in scheduled_results) / max(len(scheduled_results), 1),
            'avg_route_delay': float(np.mean([item.route_delay for item in scheduled_results])) if scheduled_results else 0.0,
            'avg_total_delay': float(np.mean([item.total_delay for item in scheduled_results])) if scheduled_results else 0.0,
            'avg_waiting_delay': float(np.mean([item.slot_waiting_delay for item in scheduled_results])) if scheduled_results else 0.0,
            'avg_candidate_paths': float(np.mean(candidate_counts)) if candidate_counts else 0.0,
            'copy_failure_rate': float(np.mean(copy_failure_rates)) if copy_failure_rates else 0.0,
            'copy_loss_rate': float(np.mean(copy_failure_rates)) if copy_failure_rates else 0.0,
        }

    def compare_frer_flow_methods(self, num_episodes: int = 100) -> Dict[str, Dict[str, float]]:
        """运行 FRER 流级算法对比。

        每个 episode 先生成一张拓扑快照，然后四种算法都在同一快照上跑，
        避免某个算法刚好遇到更容易拓扑的不公平。
        """
        if not self.enable_frer_flow_compare:
            return {}

        env, gnn_agent, mp_router, _ = self._spawn_runtime(self.env_config)
        algorithms = {
            'TS_GNN_ROUTER': [],
            'MP_TS_GNN_ROUTER': [],
            'SOURCE_DYNAMIC_FRER': [],
            'LOCAL_RISK_FRER': [],
        }

        print("\n" + "=" * 100)
        print(" " * 26 + "FRER流级对比结果")
        print("=" * 100)

        for episode in range(num_episodes):
            env.reset()
            snapshot = env.get_snapshot()
            for algo_name in algorithms.keys():
                env.load_snapshot(snapshot)
                algorithms[algo_name].append(
                    self._evaluate_frer_flow_algorithm(
                        env=env,
                        gnn_agent=gnn_agent,
                        mp_router=mp_router,
                        algorithm_name=algo_name,
                        episode_seed=episode,
                    )
                )

            if (episode + 1) % 20 == 0:
                msg = f"  FRER进度: {episode + 1}/{num_episodes}"
                print(msg)
                self._log(msg)

        all_results = {name: self._aggregate_frer_runs(runs) for name, runs in algorithms.items()}
        self._print_frer_flow_results(all_results)
        self._plot_frer_flow_comparison(
            all_results,
            save_path=(os.path.join(os.path.dirname(self.output_file), 'frer_flow_comparison.png')
                       if self.output_file else None),
        )
        return all_results

    def _aggregate_frer_runs(self, run_results):
        """聚合多轮 FRER 流级实验结果。"""
        if not run_results:
            return {
                'flow_count': 0,
                'success_flow_rate': 0.0,
                'replication_rate': 0.0,
                'avg_reliability': 0.0,
                'avg_slot_cost': 0.0,
                'deadline_satisfaction_ratio': 0.0,
                'packet_delivery_ratio': 0.0,
                'resource_utilization': 0.0,
                'duplicate_elimination_rate': 0.0,
                'deadline_feasible_rate': 0.0,
                'avg_route_delay': 0.0,
                'avg_total_delay': 0.0,
                'avg_waiting_delay': 0.0,
                'avg_candidate_paths': 0.0,
                'copy_failure_rate': 0.0,
                'copy_loss_rate': 0.0,
            }

        flow_count = int(sum(item['flow_count'] for item in run_results))
        return {
            'flow_count': flow_count,
            'success_flow_rate': sum(item['success_flow_count'] for item in run_results) / max(flow_count, 1),
            'replication_rate': sum(item['replicated_flow_count'] for item in run_results) / max(flow_count, 1),
            'avg_reliability': float(np.mean([item['avg_reliability'] for item in run_results])),
            'avg_slot_cost': float(np.mean([item['avg_slot_cost'] for item in run_results])),
            'deadline_satisfaction_ratio': float(np.mean([item['deadline_satisfaction_ratio'] for item in run_results])),
            'packet_delivery_ratio': float(np.mean([item['packet_delivery_ratio'] for item in run_results])),
            'resource_utilization': float(np.mean([item['resource_utilization'] for item in run_results])),
            'duplicate_elimination_rate': float(np.mean([item['duplicate_elimination_rate'] for item in run_results])),
            'deadline_feasible_rate': float(np.mean([item['deadline_feasible_rate'] for item in run_results])),
            'avg_route_delay': float(np.mean([item['avg_route_delay'] for item in run_results])),
            'avg_total_delay': float(np.mean([item['avg_total_delay'] for item in run_results])),
            'avg_waiting_delay': float(np.mean([item['avg_waiting_delay'] for item in run_results])),
            'avg_candidate_paths': float(np.mean([item['avg_candidate_paths'] for item in run_results])),
            'copy_failure_rate': float(np.mean([item.get('copy_failure_rate', item.get('copy_loss_rate', 0.0)) for item in run_results])),
            'copy_loss_rate': float(np.mean([item.get('copy_failure_rate', item.get('copy_loss_rate', 0.0)) for item in run_results])),
        }

    def _print_frer_flow_results(self, all_results: Dict[str, Dict[str, float]]):
        """打印 FRER 流级对比表。"""
        separator = '\n' + '=' * 100
        title = ' ' * 28 + 'FRER流级路由/复制/调度对比结果'
        line = '=' * 100

        print(separator)
        print(title)
        print(line)
        self._log(separator.lstrip('\n'))
        self._log(title)
        self._log(line)

        headers = [
            '算法',
            '流成功率',
            '复制率',
            'PDR',
            'DSR',
            '资源利用率',
            '平均等待时延(ms)',
            '平均总时延(ms)',
            '去重率',
            '副本失败率',
            '平均路径可靠性',
        ]
        table_data = []
        ordered_names = ['TS_GNN_ROUTER', 'MP_TS_GNN_ROUTER', 'SOURCE_DYNAMIC_FRER', 'LOCAL_RISK_FRER']
        for algo_name in ordered_names:
            if algo_name not in all_results:
                continue
            stats = all_results[algo_name]
            table_data.append([
                algo_name,
                f"{stats['success_flow_rate']:.2%}",
                f"{stats['replication_rate']:.2%}",
                f"{stats['packet_delivery_ratio']:.2%}",
                f"{stats['deadline_satisfaction_ratio']:.2%}",
                f"{stats['resource_utilization']:.2%}",
                f"{stats['avg_waiting_delay']:.2f}",
                f"{stats['avg_total_delay']:.2f}",
                f"{stats['duplicate_elimination_rate']:.2%}",
                f"{stats.get('copy_failure_rate', stats.get('copy_loss_rate', 0.0)):.2%}",
                f"{stats['avg_reliability']:.4f}",
            ])

        if table_data:
            table_str = tabulate(table_data, headers=headers, tablefmt='grid')
            print(table_str)
            self._log(table_str)

        msg = '\n【FRER流级附加指标】'
        print(msg)
        self._log(msg)
        extra_headers = ['算法', '平均候选路径数', '平均路由时延(ms)', '平均slot代价']
        extra_rows = []
        for algo_name in ordered_names:
            if algo_name not in all_results:
                continue
            stats = all_results[algo_name]
            extra_rows.append([
                algo_name,
                f"{stats['avg_candidate_paths']:.2f}",
                f"{stats['avg_route_delay']:.2f}",
                f"{stats['avg_slot_cost']:.2f}",
            ])
        if extra_rows:
            table_str = tabulate(extra_rows, headers=extra_headers, tablefmt='grid')
            print(table_str)
            self._log(table_str)

    def _aggregate_runs(self, run_results):
        """聚合路由算法对比结果。

        composite_score 是综合评分：成功率/按时率加分，时延/跳数/波动扣分。
        它用于直观看模型整体表现，不代表唯一论文指标。
        """
        rewards = [item['total_reward'] for item in run_results]
        delays = [item['info'].get('delay', 0.0) for item in run_results]
        hops = [item['info'].get('hops', 0.0) for item in run_results]
        success = sum(1 for item in run_results if item['info'].get('reason') in ['success', 'timeout_success'])
        on_time = sum(1 for item in run_results if item['info'].get('reason') == 'success')
        failed = len(run_results) - success

        composite_score = (
            140.0 * (success / max(len(run_results), 1))
            + 60.0 * (on_time / max(len(run_results), 1))
            - 0.18 * float(np.mean(delays))
            - 2.5 * float(np.mean(hops))
            - 0.03 * float(np.std(rewards))
            - 0.05 * float(np.std(delays))
        )

        return {
            'success_rate': success / max(len(run_results), 1),
            'on_time_rate': on_time / max(len(run_results), 1),
            'failure_rate': failed / max(len(run_results), 1),
            'avg_reward': float(np.mean(rewards)) if rewards else 0.0,
            'std_reward': float(np.std(rewards)) if rewards else 0.0,
            'avg_delay': float(np.mean(delays)) if delays else 0.0,
            'std_delay': float(np.std(delays)) if delays else 0.0,
            'min_delay': float(np.min(delays)) if delays else 0.0,
            'max_delay': float(np.max(delays)) if delays else 0.0,
            'avg_hops': float(np.mean(hops)) if hops else 0.0,
            'std_hops': float(np.std(hops)) if hops else 0.0,
            'min_hops': float(np.min(hops)) if hops else 0.0,
            'max_hops': float(np.max(hops)) if hops else 0.0,
            'composite_score': float(composite_score),
        }

    def _plot_algorithm_comparison(self, all_results: Dict[str, Dict[str, float]], title: str,
                                   save_path: Optional[str] = None):
        """绘制路由算法对比图。

        使用横向柱状图，主要是为了避免算法名太长时重叠。
        四个面板分别展示成功率、按时率、平均时延和平均跳数。
        """
        if not all_results:
            return

        algorithms = list(all_results.keys())
        colors = ['#2563EB', '#EA580C', '#16A34A', '#DC2626', '#0891B2', '#7C3AED', '#DB2777']
        if save_path:
            output_dir = os.path.dirname(save_path) or '.'
            os.makedirs(output_dir, exist_ok=True)

        def _fmt_label(name: str) -> str:
            """把内部算法名转成图上更短的标签。"""
            aliases = {
                'DIJKSTRA': 'Dijkstra',
                'TS_GNN_ROUTER': 'TS-GNN',
                'MP_TS_GNN_ROUTER': 'MP-TS-GNN',
                'SOURCE_DYNAMIC_FRER': 'Source-FRER',
                'LOCAL_RISK_FRER': 'Local-FRER',
                'SHORTEST_HOP': 'Shortest Hop',
                'ENERGY_AWARE': 'Energy Aware',
                'AODV_LIKE': 'AODV-like',
            }
            label = aliases.get(name, name.replace('_', ' ').title())
            return label

        def _annotate_hbars(ax, bars, formatter):
            """在横向柱状图末端标注数值。"""
            for bar in bars:
                value = bar.get_width()
                ax.text(
                    value,
                    bar.get_y() + bar.get_height() / 2,
                    f' {formatter(value)}',
                    ha='left',
                    va='center',
                    fontsize=8,
                    color='#111827',
                )

        labels = [_fmt_label(a) for a in algorithms]
        y = np.arange(len(algorithms))
        fig, axes = plt.subplots(2, 2, figsize=(14, max(7.5, 0.55 * len(algorithms) + 5.5)))
        axes = axes.flatten()

        panels = [
            ('success_rate', 'Success Rate', lambda v: f'{v:.0%}', (0.0, 1.08), '#2563EB'),
            ('on_time_rate', 'On-time Rate', lambda v: f'{v:.0%}', (0.0, 1.08), '#16A34A'),
            ('avg_delay', 'Average Delay (ms)', lambda v: f'{v:.1f}', None, '#EA580C'),
            ('avg_hops', 'Average Hops', lambda v: f'{v:.1f}', None, '#7C3AED'),
        ]

        for ax, (key, panel_title, formatter, xlim, color) in zip(axes, panels):
            values = [all_results[name][key] for name in algorithms]
            bars = ax.barh(y, values, color=color, alpha=0.88)
            ax.set_title(panel_title)
            ax.set_yticks(y)
            ax.set_yticklabels(labels, fontsize=9)
            ax.invert_yaxis()
            ax.grid(True, axis='x', alpha=0.22)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            if xlim is not None:
                ax.set_xlim(*xlim)
            else:
                max_value = max(values) if values else 1.0
                ax.set_xlim(0, max_value * 1.18 if max_value > 0 else 1.0)
            _annotate_hbars(ax, bars, formatter)

        fig.suptitle(title, fontsize=15, y=0.98)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'Saved comparison figure: {save_path}')
        plt.show()

    def _plot_frer_flow_comparison(self, all_results: Dict[str, Dict[str, float]], save_path: Optional[str] = None):
        """绘制 FRER 流级对比图。

        左图比较 DSR/PDR/RU/复制率；右图比较总时延和时隙等待时延。
        """
        if not all_results:
            return

        preferred_order = ['TS_GNN_ROUTER', 'MP_TS_GNN_ROUTER', 'SOURCE_DYNAMIC_FRER', 'LOCAL_RISK_FRER']
        algorithms = [name for name in preferred_order if name in all_results]
        if not algorithms:
            algorithms = list(all_results.keys())

        label_aliases = {
            'TS_GNN_ROUTER': 'TS-GNN',
            'MP_TS_GNN_ROUTER': 'MP-TS-GNN',
            'SOURCE_DYNAMIC_FRER': 'Source-FRER',
            'LOCAL_RISK_FRER': 'Local-FRER',
        }
        labels = [label_aliases.get(name, name.replace('_', ' ').title()) for name in algorithms]
        x = np.arange(len(algorithms))
        width = 0.18

        if save_path:
            output_dir = os.path.dirname(save_path) or '.'
            os.makedirs(output_dir, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

        rate_metrics = [
            ('deadline_satisfaction_ratio', 'DSR'),
            ('packet_delivery_ratio', 'PDR'),
            ('resource_utilization', 'RU'),
            ('replication_rate', 'Replication'),
        ]
        for idx, (key, name) in enumerate(rate_metrics):
            values = [all_results[algo][key] for algo in algorithms]
            bars = axes[0].bar(x + (idx - 1.5) * width, values, width=width, label=name)
            for bar in bars:
                value = bar.get_height()
                axes[0].text(bar.get_x() + bar.get_width() / 2, value, f'{value:.0%}', ha='center', va='bottom', fontsize=8)
        axes[0].set_title('FRER Flow Ratios')
        axes[0].set_ylabel('Ratio')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels)
        axes[0].set_ylim(0, 1.08)
        axes[0].grid(True, axis='y', alpha=0.22)
        axes[0].legend(frameon=False, ncol=2)

        delay_values = [all_results[algo]['avg_total_delay'] for algo in algorithms]
        wait_values = [all_results[algo]['avg_waiting_delay'] for algo in algorithms]
        bars_total = axes[1].bar(x - width / 2, delay_values, width=width * 1.3, color='#2563EB', label='Total Delay')
        bars_wait = axes[1].bar(x + width / 2, wait_values, width=width * 1.3, color='#EA580C', label='Slot Waiting')
        for bars in [bars_total, bars_wait]:
            for bar in bars:
                value = bar.get_height()
                axes[1].text(bar.get_x() + bar.get_width() / 2, value, f'{value:.1f}', ha='center', va='bottom', fontsize=8)
        axes[1].set_title('FRER Delay Components')
        axes[1].set_ylabel('Delay (ms)')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels)
        axes[1].grid(True, axis='y', alpha=0.22)
        axes[1].legend(frameon=False)

        fig.suptitle('FRER Flow-Level Comparison', fontsize=15)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f'Saved FRER figure: {save_path}')
        plt.show()
    def _log(self, msg: str):
        """把重要输出同时写入内存 buffer，最后保存到 txt 文件。"""
        self.output_buffer.append(msg)

    def _save_results_to_file(self):
        """保存终端输出副本。"""
        if not self.output_file:
            return
        os.makedirs(os.path.dirname(self.output_file) if os.path.dirname(self.output_file) else '.', exist_ok=True)
        with open(self.output_file, 'w', encoding='utf-8') as f:
            for line in self.output_buffer:
                f.write(line + '\n')
        print(f"\n✓ 结果已保存到: {self.output_file}")

    def _get_obs(self, env: Optional[EnhancedRoutingEnv] = None):
        """获取指定环境的 TS-GNN 局部图观测。"""
        target_env = env or self.env
        return target_env.prepare_decision_observation()

    def evaluate_algorithm(self, agent, algorithm_name: str, num_episodes: int = 100, verbose: bool = True) -> Dict[str, float]:
        """评估一个路由算法的基础路径指标。

        主要用于 baseline 模式：
            success_rate、on_time_rate、avg_delay、avg_hops、composite_score。
        """
        results = {
            'rewards': [],
            'delays': [],
            'hops': [],
            'success': 0,
            'on_time': 0,
            'failed': 0,
            'paths': [],
        }

        if verbose:
            msg = f"\n评估 {algorithm_name} ({num_episodes} 轮)..."
            print(msg)
            self._log(msg)

        for episode in range(num_episodes):
            self.env.reset()
            obs = self._get_obs()
            total_reward = 0.0
            path = [self.env.current_node]

            for _ in range(self.env.max_steps):
                if algorithm_name == 'MP_TS_GNN_ROUTER':
                    candidates = self.multi_path_router.search_paths(self.env, self.gnn_agent)
                    if not candidates:
                        info = {'reason': 'no_path_found', 'delay': 0.0, 'hops': 0.0}
                        total_reward = -20.0
                        path = [self.env.source]
                    else:
                        best = candidates[0]
                        info = {
                            'reason': best.reason,
                            'delay': best.total_delay,
                            'hops': best.hop_count,
                        }
                        total_reward = best.total_reward
                        path = list(best.path_nodes)
                    done = True
                    break

                if isinstance(agent, TSGNNRouterAgent):
                    action = agent.select_action(obs, training=False)
                else:
                    mask = self.env.get_action_mask()
                    action = agent.select_action(None, mask, training=False)

                _, reward, done, info = self.env.step(action, return_state=False)
                total_reward += reward
                path.append(self.env.current_node)

                if done:
                    break
                if isinstance(agent, TSGNNRouterAgent):
                    obs = self._get_obs()

            results['rewards'].append(total_reward)
            results['delays'].append(info.get('delay', 0.0))
            results['hops'].append(info.get('hops', 0.0))
            results['paths'].append(path)
            reason = info.get('reason')
            if reason in ['success', 'timeout_success']:
                results['success'] += 1
                if reason == 'success':
                    results['on_time'] += 1
            else:
                results['failed'] += 1

            if hasattr(agent, 'reset'):
                agent.reset()

            if verbose and (episode + 1) % 20 == 0:
                msg = f"  进度: {episode + 1}/{num_episodes} | 成功率: {results['success'] / (episode + 1):.2%}"
                print(msg)
                self._log(msg)

        composite_score = (
            140.0 * (results['success'] / num_episodes)
            + 60.0 * (results['on_time'] / num_episodes)
            - 0.18 * float(np.mean(results['delays']))
            - 2.5 * float(np.mean(results['hops']))
            - 0.03 * float(np.std(results['rewards']))
            - 0.05 * float(np.std(results['delays']))
        )

        return {
            'success_rate': results['success'] / num_episodes,
            'on_time_rate': results['on_time'] / num_episodes,
            'failure_rate': results['failed'] / num_episodes,
            'avg_reward': float(np.mean(results['rewards'])),
            'std_reward': float(np.std(results['rewards'])),
            'avg_delay': float(np.mean(results['delays'])),
            'std_delay': float(np.std(results['delays'])),
            'min_delay': float(np.min(results['delays'])) if results['delays'] else 0.0,
            'max_delay': float(np.max(results['delays'])) if results['delays'] else 0.0,
            'avg_hops': float(np.mean(results['hops'])),
            'std_hops': float(np.std(results['hops'])),
            'min_hops': float(np.min(results['hops'])) if results['hops'] else 0.0,
            'max_hops': float(np.max(results['hops'])) if results['hops'] else 0.0,
            'composite_score': float(composite_score),
        }

    def compare_all_baselines(self, num_episodes: int = 100):
        """完整基线对比：TS-GNN、MP-TS-GNN 和多个传统路由策略。"""
        all_results = {}
        gnn_stats = self.evaluate_algorithm(self.gnn_agent, 'TS_GNN_ROUTER', num_episodes)
        all_results['TS_GNN_ROUTER'] = gnn_stats

        if self.enable_multi_path_compare:
            mp_stats = self.evaluate_algorithm(self.gnn_agent, 'MP_TS_GNN_ROUTER', num_episodes)
            all_results['MP_TS_GNN_ROUTER'] = mp_stats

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

        self._print_comparison_results(all_results)
        self._plot_algorithm_comparison(
            all_results,
            title='Baseline vs TS-GNN vs MultiPath TS-GNN Comparison',
            save_path=(os.path.join(os.path.dirname(self.output_file), 'baseline_comparison.png')
                       if self.output_file else None),
        )
        return all_results

    def compare_core_methods(self, num_episodes: int = 100) -> Dict[str, Dict[str, float]]:
        """核心论文对比：Dijkstra、TS-GNN单路径、TS-GNN多路径并发。"""
        env, gnn_agent, mp_router, baseline_agent = self._spawn_runtime(self.env_config)
        algorithms = {
            'DIJKSTRA': [],
            'TS_GNN_ROUTER': [],
            'MP_TS_GNN_ROUTER': [],
        }

        print(f"\n开始核心对比实验 ({num_episodes} 轮/算法)...")
        print('-' * 80)

        for episode in range(num_episodes):
            env.reset()
            snapshot = env.get_snapshot()

            for algo_name in algorithms.keys():
                env.load_snapshot(snapshot)
                if algo_name == 'DIJKSTRA':
                    baseline_agent.reset()
                episode_result = self._evaluate_single_episode(
                    env=env,
                    gnn_agent=gnn_agent,
                    mp_router=mp_router,
                    baseline_agent=baseline_agent,
                    algorithm_name=algo_name,
                )
                algorithms[algo_name].append(episode_result)

            if (episode + 1) % 20 == 0:
                msg = f"  进度: {episode + 1}/{num_episodes}"
                print(msg)
                self._log(msg)

        all_results = {name: self._aggregate_runs(runs) for name, runs in algorithms.items()}
        self._print_core_results(all_results)

        if self.enable_frer_flow_compare:
            self.compare_frer_flow_methods(num_episodes=num_episodes)

        self._plot_algorithm_comparison(
            all_results,
            title='Dijkstra vs TS-GNN vs MultiPath TS-GNN Core Comparison',
            save_path=(os.path.join(os.path.dirname(self.output_file), 'core_comparison.png')
                       if self.output_file else None),
        )
        return all_results

    def _print_core_results(self, all_results: Dict[str, Dict[str, float]]):
        """打印核心三方对比结果。"""
        separator = '\n' + '=' * 100
        title = ' ' * 28 + 'Dijkstra vs TS-GNN vs 多路径并发对比'
        line = '=' * 100

        print(separator)
        print(title)
        print(line)
        self._log(separator.lstrip('\n'))
        self._log(title)
        self._log(line)

        headers = ['算法', '成功率', '按时率', '失败率', '平均延迟(ms)', '平均跳数', '综合评分']
        table_data = []
        ordered_names = ['DIJKSTRA', 'TS_GNN_ROUTER', 'MP_TS_GNN_ROUTER']
        for algo_name in ordered_names:
            stats = all_results[algo_name]
            table_data.append([
                algo_name,
                f"{stats['success_rate']:.2%}",
                f"{stats['on_time_rate']:.2%}",
                f"{stats['failure_rate']:.2%}",
                f"{stats['avg_delay']:.2f}",
                f"{stats['avg_hops']:.2f}",
                f"{stats['composite_score']:.2f}",
            ])

        table_str = tabulate(table_data, headers=headers, tablefmt='grid')
        print(table_str)
        self._log(table_str)

    def run_parameter_sweep(self, sweep_values, sweep_mode: str = 'speed', num_episodes: int = 30,
                            save_plot_path: Optional[str] = None) -> Dict[str, Dict[str, Dict[str, float]]]:
        """对速度或背景负载做参数扫图。

        sweep_mode='speed' 时改变 node_speed_range；
        sweep_mode='load' 时改变 queue_bg_arrival_rate。
        """
        sweep_mode = str(sweep_mode).lower()
        sweep_results = {}
        base_env_config = copy.deepcopy(self.env_config)

        for value in sweep_values:
            env_config = copy.deepcopy(base_env_config)
            if sweep_mode == 'speed':
                speed = float(value)
                env_config['node_speed_range'] = (speed, speed)
            elif sweep_mode == 'load':
                env_config['queue_bg_arrival_rate'] = float(value)
            else:
                raise ValueError('sweep_mode 仅支持 speed 或 load')

            env, gnn_agent, mp_router, baseline_agent = self._spawn_runtime(env_config)
            run_buffer = {
                'DIJKSTRA': [],
                'TS_GNN_ROUTER': [],
                'MP_TS_GNN_ROUTER': [],
            }

            for _ in range(num_episodes):
                env.reset()
                snapshot = env.get_snapshot()
                for algo_name in run_buffer.keys():
                    env.load_snapshot(snapshot)
                    if algo_name == 'DIJKSTRA':
                        baseline_agent.reset()
                    result = self._evaluate_single_episode(
                        env=env,
                        gnn_agent=gnn_agent,
                        mp_router=mp_router,
                        baseline_agent=baseline_agent,
                        algorithm_name=algo_name,
                    )
                    run_buffer[algo_name].append(result)

            sweep_results[value] = {name: self._aggregate_runs(items) for name, items in run_buffer.items()}
            print(f"✓ 完成参数点 {value}")

        x_label = 'UAV Speed (m/s)' if sweep_mode == 'speed' else 'Background Arrival Rate'
        title = '多路径核心对比：成功率与端到端时延'
        plot_parameter_sweep_curves(sweep_results, list(sweep_values), save_path=save_plot_path,
                                    x_label=x_label, title=title)
        return sweep_results

    def _print_comparison_results(self, all_results: Dict[str, Dict[str, float]]):
        """打印 baseline 模式的详细对比表和排名。"""
        separator = '\n' + '=' * 100
        title = ' ' * 30 + 'TS-GNN-Router vs 基准算法对比结果'
        line = '=' * 100

        print(separator)
        print(title)
        print(line)
        self._log(separator.lstrip('\n'))
        self._log(title)
        self._log(line)

        print('\n【成功率与路由质量】')
        self._log('\n【成功率与路由质量】')
        headers1 = ['算法', '成功率', '按时率', '失败率', '平均延迟(ms)', '平均跳数', '综合评分']
        table_data1 = []
        for algo_name, stats in all_results.items():
            table_data1.append([
                algo_name,
                f"{stats['success_rate']:.2%}",
                f"{stats['on_time_rate']:.2%}",
                f"{stats['failure_rate']:.2%}",
                f"{stats['avg_delay']:.2f}",
                f"{stats['avg_hops']:.2f}",
                f"{stats['composite_score']:.2f}",
            ])
        table_str = tabulate(table_data1, headers=headers1, tablefmt='grid')
        print(table_str)
        self._log(table_str)

        print('\n【奖励统计】')
        self._log('\n【奖励统计】')
        headers2 = ['算法', '平均奖励', '奖励稳定性(std)']
        table_data2 = []
        for algo_name, stats in all_results.items():
            table_data2.append([
                algo_name,
                f"{stats['avg_reward']:.2f}",
                f"{stats['std_reward']:.2f}",
            ])
        table_str = tabulate(table_data2, headers=headers2, tablefmt='grid')
        print(table_str)
        self._log(table_str)

        msg = '\n【性能排名】'
        print(msg)
        self._log(msg)

        msg = '\n🏆 成功率排名:'
        print(msg)
        self._log(msg)
        sorted_by_success = sorted(all_results.items(), key=lambda x: x[1]['success_rate'], reverse=True)
        for rank, (algo_name, stats) in enumerate(sorted_by_success, 1):
            msg = f"  {rank}. {algo_name:15s} - {stats['success_rate']:.2%}"
            print(msg)
            self._log(msg)

        msg = '\n⚡ 最低延迟排名:'
        print(msg)
        self._log(msg)
        sorted_by_delay = sorted(all_results.items(), key=lambda x: x[1]['avg_delay'])
        for rank, (algo_name, stats) in enumerate(sorted_by_delay, 1):
            msg = f"  {rank}. {algo_name:15s} - {stats['avg_delay']:.2f}ms"
            print(msg)
            self._log(msg)

        msg = '\n🎯 最少跳数排名:'
        print(msg)
        self._log(msg)
        sorted_by_hops = sorted(all_results.items(), key=lambda x: x[1]['avg_hops'])
        for rank, (algo_name, stats) in enumerate(sorted_by_hops, 1):
            msg = f"  {rank}. {algo_name:15s} - {stats['avg_hops']:.2f}跳"
            print(msg)
            self._log(msg)

        msg = '\n📌 综合评分排名:'
        print(msg)
        self._log(msg)
        sorted_by_score = sorted(all_results.items(), key=lambda x: x[1]['composite_score'], reverse=True)
        for rank, (algo_name, stats) in enumerate(sorted_by_score, 1):
            msg = f"  {rank}. {algo_name:15s} - {stats['composite_score']:.2f}"
            print(msg)
            self._log(msg)

        if 'TS_GNN_ROUTER' in all_results:
            msg = '\n【TS-GNN-Router性能改进】'
            print(msg)
            self._log(msg)
            gnn_stats = all_results['TS_GNN_ROUTER']
            for algo_name, other_stats in all_results.items():
                if algo_name == 'TS_GNN_ROUTER':
                    continue
                success_improvement = ((gnn_stats['success_rate'] - other_stats['success_rate']) / (other_stats['success_rate'] + 1e-6) * 100)
                delay_improvement = ((other_stats['avg_delay'] - gnn_stats['avg_delay']) / (other_stats['avg_delay'] + 1e-6) * 100)
                hops_improvement = ((other_stats['avg_hops'] - gnn_stats['avg_hops']) / (other_stats['avg_hops'] + 1e-6) * 100)
                msg = f"\n  vs {algo_name}:"
                print(msg)
                self._log(msg)
                for line_msg in [
                    f"    成功率提升: {success_improvement:+.2f}%",
                    f"    延迟降低: {delay_improvement:+.2f}%",
                    f"    跳数降低: {hops_improvement:+.2f}%",
                ]:
                    print(line_msg)
                    self._log(line_msg)

        msg = '\n' + '=' * 100
        print(msg + '\n')
        self._log(msg)


if __name__ == '__main__':
    # 直接运行本文件时，从统一配置区和命令行参数读取实验设置。
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_experiment_dir = resolve_experiment_dir(script_dir, EXPERIMENT_DIR)
    default_checkpoint = (
        os.path.join(default_experiment_dir, 'checkpoints', CHECKPOINT_NAME)
        if default_experiment_dir else None
    )
    default_config = (
        os.path.join(default_experiment_dir, 'config.json')
        if default_experiment_dir else None
    )

    # argparse 使同一个脚本可以通过 --mode 选择 baseline/core/sweep 三种实验。
    parser = argparse.ArgumentParser(description='对比TS-GNN-Router与基准算法')
    parser.add_argument('--checkpoint', type=str,
                        default=default_checkpoint,
                        help='GNN模型检查点路径')
    parser.add_argument('--config', type=str,
                        default=default_config,
                        help='配置文件路径')
    parser.add_argument('--episodes', type=int, default=100,
                        help='每个算法的评估轮数')
    parser.add_argument('--mode', type=str, default='baseline', choices=['baseline', 'core', 'sweep'],
                        help='baseline=原有全基线对比，core=论文三方核心对比，sweep=参数扫图')
    parser.add_argument('--mp-strategy', type=str, default=MULTI_PATH_STRATEGY,
                        choices=['concurrent', 'hot_standby', 'best_path'],
                        help='多路径策略：并发冗余 / 主备切换 / 仅最优候选')
    parser.add_argument('--frer-flow-count', type=int, default=3,
                        help='FRER流级评估时每轮生成的业务流数量')
    parser.add_argument('--disable-frer-flow-compare', action='store_true',
                        help='关闭FRER流级对比')
    parser.add_argument('--sweep-mode', type=str, default='speed', choices=['speed', 'load'],
                        help='参数扫图模式：speed=飞行速度，load=背景负载')
    parser.add_argument('--sweep-values', type=str, default='',
                        help='参数扫图取值，逗号分隔。speed示例: 10,20,30,40,50；load示例: 0.1,0.2,0.3,0.4,0.5')
    parser.add_argument('--sweep-episodes', type=int, default=30,
                        help='参数扫图时每个参数点的评估轮数')
    parser.add_argument('--plot-file', type=str, default='',
                        help='参数扫图图片输出路径')
    args = parser.parse_args()

    if not args.checkpoint or not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'检查点文件不存在: {args.checkpoint}')

    print(f"实验目录: {default_experiment_dir}")
    print(f"使用checkpoint: {args.checkpoint}")
    print(f"使用config: {args.config}")

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = os.path.join(script_dir, 'runs', 'compare_gnn', timestamp)
    os.makedirs(run_dir, exist_ok=True)
    output_file = os.path.join(run_dir, f'compare_gnn_results_{timestamp}.txt')

    comparator = GNNExperimentComparator(
        args.checkpoint,
        args.config,
        output_file=output_file,
        mp_strategy=args.mp_strategy,
        enable_frer_flow_compare=not args.disable_frer_flow_compare,
        frer_flow_count=args.frer_flow_count,
    )

    separator = '\n' + '=' * 100
    title_map = {
        'baseline': '开始TS-GNN-Router vs 基准算法对比实验',
        'core': '开始Dijkstra vs TS-GNN vs 多路径并发核心对比实验',
        'sweep': '开始参数扫图实验（速度 / 负载）',
    }
    title = ' ' * 25 + title_map.get(args.mode, '开始对比实验')
    line = '=' * 100
    print(separator)
    print(title)
    print(line)
    comparator._log(separator.lstrip('\n'))
    comparator._log(title)
    comparator._log(line)

    if args.mode == 'baseline':
        # 全基线对比：适合初步证明 TS-GNN 比传统策略好。
        comparator.compare_all_baselines(num_episodes=args.episodes)
    elif args.mode == 'core':
        # 核心论文对比：Dijkstra、TS-GNN、MP-TS-GNN，并可附带 FRER 流级对比。
        comparator.compare_core_methods(num_episodes=args.episodes)
    else:
        # 参数扫图：观察速度/负载变化时算法鲁棒性。
        if args.sweep_values.strip():
            sweep_values = [float(x) for x in args.sweep_values.split(',') if x.strip()]
        else:
            sweep_values = [10, 20, 30, 40, 50] if args.sweep_mode == 'speed' else [0.1, 0.2, 0.3, 0.4, 0.5]

        plot_file = args.plot_file.strip()
        if not plot_file:
            plot_file = os.path.join(run_dir, f"sweep_{args.sweep_mode}_{timestamp}.png")

        comparator.run_parameter_sweep(
            sweep_values=sweep_values,
            sweep_mode=args.sweep_mode,
            num_episodes=args.sweep_episodes,
            save_plot_path=plot_file,
        )

    msg = '\n✓ 对比实验完成！'
    print(msg)
    comparator._log(msg)
    comparator._save_results_to_file()


