"""
GNN 路由器评估脚本
Evaluation Script for TS-GNN-Router
"""
import argparse
import json
import os
from datetime import datetime
from typing import Dict, Optional

import numpy as np
from tabulate import tabulate

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from common.flow import generate_flows
from stage2_frer.frer_manager import FRERManager
from stage2_frer.frer_packet_simulator import FRERPacketSimulator
from stage2_frer.scheduler import SlotScheduler
from stage1_routing.ts_gnn_router import TSGNNRouterAgent
from stage2_frer.mp_gnn_router import MultiPathGNNRouter
from visualize import RoutingVisualizer


def find_latest_experiment(script_dir: str, prefix: str = 'ts_gnn_router_') -> Optional[str]:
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


class GNNModelEvaluator:
    def __init__(self, checkpoint_path: str, config_path: Optional[str] = None,
                 strict_realistic_eval: bool = True,
                 enable_multi_path: bool = False,
                 beam_width: int = 3,
                 topk_paths: int = 5,
                 enable_frer_flow_eval: bool = True,
                 frer_flow_count: int = 3):
        self.checkpoint_path = checkpoint_path
        self.strict_realistic_eval = strict_realistic_eval
        self.enable_multi_path = enable_multi_path
        self.enable_frer_flow_eval = bool(enable_frer_flow_eval)
        self.frer_flow_count = max(1, int(frer_flow_count))
        self.beam_width = max(1, int(beam_width))
        self.topk_paths = max(1, int(topk_paths))

        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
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

        if self.strict_realistic_eval:
            self.env_config['require_connected_topology'] = False
            self.env_config['enable_connected_topology_fallback'] = False

        self.env = EnhancedRoutingEnv(self.env_config)
        self.agent = TSGNNRouterAgent(self.agent_config)
        self.agent.load(checkpoint_path)
        self.multi_path_router = MultiPathGNNRouter(
            beam_width=self.beam_width,
            topk_paths=self.topk_paths,
            max_steps=self.env.max_steps,
        )
        self.frer_manager = FRERManager()
        self.slot_scheduler = SlotScheduler()

        print(f"✓ GNN模型加载成功: {checkpoint_path}")
        print(f"✓ 环境配置: {self.env_config['num_nodes']}节点, 业务类型: {self.env_config['service_class'].name}")
        print(f"✓ 评估模式: {'严格真实随机拓扑' if self.strict_realistic_eval else '连通拓扑筛选模式'}")
        print(f"✓ 路由模式: {'多路径(Beam Search)' if self.enable_multi_path else '单路径'}")

    def _run_single_path_episode(self):
        self.env.reset()
        obs = self._get_obs()
        total_reward = 0.0
        path = [self.env.current_node]

        info = {'reason': 'unknown', 'delay': 0.0, 'hops': 0, 'link_quality': 0.0}
        for _ in range(self.env.max_steps):
            action = self.agent.select_action(obs, training=False)
            _, reward, done, info = self.env.step(action, return_state=False)
            total_reward += reward
            path.append(self.env.current_node)

            if done:
                break
            obs = self._get_obs()

        return {
            'total_reward': float(total_reward),
            'info': info,
            'path': path,
            'candidate_count': 1,
            'best_path_score': 0.0,
        }

    def _run_multi_path_episode(self):
        self.env.reset()
        candidate_paths = self.multi_path_router.search_paths(self.env, self.agent)

        if not candidate_paths:
            return {
                'total_reward': -20.0,
                'info': {'reason': 'no_path_found', 'delay': 0.0, 'hops': 0, 'link_quality': 0.0},
                'path': [self.env.source],
                'candidate_count': 0,
                'best_path_score': 0.0,
            }

        best = candidate_paths[0]
        reason = best.reason if best.reason else 'unknown'
        info = {
            'reason': reason,
            'delay': best.total_delay,
            'hops': best.hop_count,
            'link_quality': best.avg_link_quality,
        }
        return {
            'total_reward': float(best.total_reward),
            'info': info,
            'path': list(best.path_nodes),
            'candidate_count': len(candidate_paths),
            'best_path_score': float(best.branch_score),
        }

    def _run_frer_flow_episode(self, episode_seed: int = 0) -> Dict[str, float]:
        self.env.reset()
        flows = generate_flows(
            num_flows=self.frer_flow_count,
            num_nodes=self.env.num_nodes,
            source=self.env.source,
            destination=self.env.destination,
            seed=episode_seed,
        )

        self.frer_manager.reset_received_packets()
        decisions = []
        route_delays: Dict[int, float] = {}
        queue_delays: Dict[int, float] = {}

        for flow in flows:
            decision = self.multi_path_router.plan_flow_frer(self.env, self.agent, flow)
            decisions.append(decision)
            route_delays[flow.flow_id] = float(decision.primary_path.total_delay) if decision.primary_path is not None else float(flow.deadline)
            queue_delays[flow.flow_id] = 0.0

        scheduled_results, schedule_metrics = self.slot_scheduler.schedule_flows(
            flows,
            route_delays=route_delays,
            queue_delays=queue_delays,
        )

        accepted_packets = 0
        duplicate_packets = 0
        redundant_copy_budget = 0
        replicated_flow_count = 0
        reliability_values = []
        slot_cost_values = []
        copy_failure_values = []
        delivered_flow_count = 0

        for decision in decisions:
            reliability_values.append(float(decision.reliability_estimate))
            slot_cost_values.append(float(decision.resource_cost_slots))

            if decision.should_replicate:
                replicated_flow_count += 1

            if decision.primary_path is None:
                continue

            packet_id = f"{episode_seed}-{decision.flow.flow_id}"
            simulation = FRERPacketSimulator(seed=episode_seed * 1000 + decision.flow.flow_id).simulate_decision(
                self.env,
                decision,
                packet_id=packet_id,
                enable_random_loss=True,
            )
            delivered_flow_count += int(simulation.delivered)
            accepted_packets += simulation.accepted_packets
            duplicate_packets += simulation.duplicate_packets
            redundant_copy_budget += simulation.redundant_copy_budget
            copy_failure_values.append(simulation.copy_failure_rate)

        route_delay_values = [item.route_delay for item in scheduled_results]
        total_delay_values = [item.total_delay for item in scheduled_results]
        waiting_delay_values = [item.slot_waiting_delay for item in scheduled_results]
        deadline_feasible_count = sum(int(item.feasible) for item in scheduled_results)

        return {
            'flow_count': len(flows),
            'success_flow_count': delivered_flow_count,
            'replicated_flow_count': replicated_flow_count,
            'avg_reliability': float(np.mean(reliability_values)) if reliability_values else 0.0,
            'avg_slot_cost': float(np.mean(slot_cost_values)) if slot_cost_values else 0.0,
            'deadline_satisfaction_ratio': float(schedule_metrics['deadline_satisfaction_ratio']),
            'packet_delivery_ratio': accepted_packets / max(len(flows), 1),
            'resource_utilization': float(schedule_metrics['resource_utilization']),
            'duplicate_elimination_rate': duplicate_packets / max(redundant_copy_budget, 1),
            'deadline_feasible_rate': deadline_feasible_count / max(len(scheduled_results), 1),
            'avg_route_delay': float(np.mean(route_delay_values)) if route_delay_values else 0.0,
            'avg_total_delay': float(np.mean(total_delay_values)) if total_delay_values else 0.0,
            'avg_waiting_delay': float(np.mean(waiting_delay_values)) if waiting_delay_values else 0.0,
            'avg_candidate_paths': float(np.mean([d.metadata.get('candidate_count', 0) for d in decisions])) if decisions else 0.0,
            'copy_failure_rate': float(np.mean(copy_failure_values)) if copy_failure_values else 0.0,
            'copy_loss_rate': float(np.mean(copy_failure_values)) if copy_failure_values else 0.0,
        }

    @staticmethod
    def _extract_topology_delta(before_stats: Dict[str, float], after_stats: Dict[str, float]) -> Dict[str, float]:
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

    def _get_obs(self) -> Dict[str, np.ndarray]:
        return self.env.prepare_decision_observation()

    def evaluate_initial_connectivity(self, num_episodes: int = 100, verbose: bool = True) -> Dict[str, float]:
        """独立统计单次随机初始化下的源到目的初始连通率，不受策略影响。"""
        original_require_connected = self.env.require_connected_topology
        original_enable_fallback = self.env.enable_connected_topology_fallback

        try:
            self.env.require_connected_topology = False
            self.env.enable_connected_topology_fallback = False
            self.env.config['require_connected_topology'] = False
            self.env.config['enable_connected_topology_fallback'] = False

            connected_count = 0
            for episode in range(num_episodes):
                self.env.reset()
                connected_count += int(self.env._is_connected())
                if verbose and (episode + 1) % 50 == 0:
                    print(f"连通性测试进度: {episode + 1}/{num_episodes} | 单次连通率: {connected_count / (episode + 1):.2%}")
        finally:
            self.env.require_connected_topology = original_require_connected
            self.env.enable_connected_topology_fallback = original_enable_fallback
            self.env.config['require_connected_topology'] = original_require_connected
            self.env.config['enable_connected_topology_fallback'] = original_enable_fallback

        return {
            'num_episodes': num_episodes,
            'initial_connectivity_rate': connected_count / max(num_episodes, 1),
        }

    def evaluate(self, num_episodes: int = 100, verbose: bool = True) -> Dict[str, float]:
        results = {
            'rewards': [],
            'delays': [],
            'hops': [],
            'candidate_counts': [],
            'best_path_scores': [],
            'success': 0,
            'on_time': 0,
            'timeout': 0,
            'failed': 0,
            'paths': [],
            'reason_counts': {},
        }
        frer_flow_results = {
            'flow_count': 0,
            'success_flow_count': 0,
            'replicated_flow_count': 0,
            'avg_reliability': [],
            'avg_slot_cost': [],
            'deadline_satisfaction_ratio': [],
            'packet_delivery_ratio': [],
            'resource_utilization': [],
            'duplicate_elimination_rate': [],
            'deadline_feasible_rate': [],
            'avg_route_delay': [],
            'avg_total_delay': [],
            'avg_waiting_delay': [],
            'avg_candidate_paths': [],
            'copy_failure_rate': [],
        }

        print(f"\n开始评估TS-GNN-Router ({num_episodes} 轮)...")
        print('-' * 80)
        topo_stats_before = self.env.get_topology_stats()

        for episode in range(num_episodes):
            episode_result = self._run_multi_path_episode() if self.enable_multi_path else self._run_single_path_episode()
            info = episode_result['info']

            results['rewards'].append(episode_result['total_reward'])
            results['delays'].append(info.get('delay', 0.0))
            results['hops'].append(info.get('hops', 0.0))
            results['paths'].append(episode_result['path'])
            results['candidate_counts'].append(episode_result['candidate_count'])
            results['best_path_scores'].append(episode_result['best_path_score'])

            reason = info.get('reason', 'unknown')
            results['reason_counts'][reason] = results['reason_counts'].get(reason, 0) + 1
            if reason == 'success':
                results['success'] += 1
                results['on_time'] += 1
            elif reason == 'timeout_success':
                results['success'] += 1
                results['timeout'] += 1
            else:
                results['failed'] += 1

            if self.enable_frer_flow_eval:
                frer_metrics = self._run_frer_flow_episode(episode_seed=episode)
                frer_flow_results['flow_count'] += int(frer_metrics['flow_count'])
                frer_flow_results['success_flow_count'] += int(frer_metrics['success_flow_count'])
                frer_flow_results['replicated_flow_count'] += int(frer_metrics['replicated_flow_count'])
                for key in [
                    'avg_reliability',
                    'avg_slot_cost',
                    'deadline_satisfaction_ratio',
                    'packet_delivery_ratio',
                    'resource_utilization',
                    'duplicate_elimination_rate',
                    'deadline_feasible_rate',
                    'avg_route_delay',
                    'avg_total_delay',
                    'avg_waiting_delay',
                    'avg_candidate_paths',
                    'copy_failure_rate',
                ]:
                    frer_flow_results[key].append(float(frer_metrics[key]))

            if verbose and (episode + 1) % 20 == 0:
                print(f"进度: {episode + 1}/{num_episodes} | 成功率: {results['success'] / (episode + 1):.2%}")

        print('-' * 80)
        stats = self._calculate_statistics(results, num_episodes)
        stats['topology_stats'] = self._extract_topology_delta(topo_stats_before, self.env.get_topology_stats())
        topology_only_stats = self.evaluate_initial_connectivity(num_episodes=num_episodes, verbose=False)
        stats['topology_only_stats'] = topology_only_stats
        if self.enable_frer_flow_eval:
            stats['frer_flow_stats'] = {
                'flow_count': frer_flow_results['flow_count'],
                'success_flow_rate': frer_flow_results['success_flow_count'] / max(frer_flow_results['flow_count'], 1),
                'replication_rate': frer_flow_results['replicated_flow_count'] / max(frer_flow_results['flow_count'], 1),
                'avg_reliability': float(np.mean(frer_flow_results['avg_reliability'])) if frer_flow_results['avg_reliability'] else 0.0,
                'avg_slot_cost': float(np.mean(frer_flow_results['avg_slot_cost'])) if frer_flow_results['avg_slot_cost'] else 0.0,
                'deadline_satisfaction_ratio': float(np.mean(frer_flow_results['deadline_satisfaction_ratio'])) if frer_flow_results['deadline_satisfaction_ratio'] else 0.0,
                'packet_delivery_ratio': float(np.mean(frer_flow_results['packet_delivery_ratio'])) if frer_flow_results['packet_delivery_ratio'] else 0.0,
                'resource_utilization': float(np.mean(frer_flow_results['resource_utilization'])) if frer_flow_results['resource_utilization'] else 0.0,
                'duplicate_elimination_rate': float(np.mean(frer_flow_results['duplicate_elimination_rate'])) if frer_flow_results['duplicate_elimination_rate'] else 0.0,
                'deadline_feasible_rate': float(np.mean(frer_flow_results['deadline_feasible_rate'])) if frer_flow_results['deadline_feasible_rate'] else 0.0,
                'avg_route_delay': float(np.mean(frer_flow_results['avg_route_delay'])) if frer_flow_results['avg_route_delay'] else 0.0,
                'avg_total_delay': float(np.mean(frer_flow_results['avg_total_delay'])) if frer_flow_results['avg_total_delay'] else 0.0,
                'avg_waiting_delay': float(np.mean(frer_flow_results['avg_waiting_delay'])) if frer_flow_results['avg_waiting_delay'] else 0.0,
                'avg_candidate_paths': float(np.mean(frer_flow_results['avg_candidate_paths'])) if frer_flow_results['avg_candidate_paths'] else 0.0,
                'copy_failure_rate': float(np.mean(frer_flow_results['copy_failure_rate'])) if frer_flow_results['copy_failure_rate'] else 0.0,
                'copy_loss_rate': float(np.mean(frer_flow_results['copy_failure_rate'])) if frer_flow_results['copy_failure_rate'] else 0.0,
            }
        self._print_results(stats)
        return stats

    def evaluate_multi_service(self, num_episodes_per_class: int = 50):
        print("\n" + "=" * 80)
        print(" " * 24 + "TS-GNN-Router多业务类型评估")
        print("=" * 80)

        service_classes = [
            ServiceClass.EMERGENCY,
            ServiceClass.REAL_TIME,
            ServiceClass.NORMAL,
            ServiceClass.BACKGROUND,
        ]
        deadlines = [150.0, 350.0, 600.0, 1200.0]
        all_results = {}

        for service_class, deadline in zip(service_classes, deadlines):
            print(f"\n测试业务类型: {service_class.name} (Deadline: {deadline}ms)")
            self.env.service_class = service_class
            self.env.deadline = deadline
            stats = self.evaluate(num_episodes=num_episodes_per_class, verbose=False)
            all_results[service_class.name] = stats

        self._print_multi_service_comparison(all_results)
        return all_results

    def compare_checkpoints(self, checkpoint_paths: Dict[str, str], num_episodes: int = 100):
        all_stats = {}

        print("\n" + "=" * 80)
        print(" " * 25 + "GNN多检查点对比评估")
        print("=" * 80)
        print(f"\n将评估 {len(checkpoint_paths)} 个检查点，每个评估 {num_episodes} 轮\n")

        for idx, (name, path) in enumerate(checkpoint_paths.items(), 1):
            if not os.path.exists(path):
                print(f"⚠️ 跳过不存在的检查点: {name} -> {path}")
                continue

            print(f"\n{'=' * 80}")
            print(f"[{idx}/{len(checkpoint_paths)}] 正在评估: {name}")
            print(f"检查点路径: {path}")
            print('=' * 80)

            self.agent.load(path)
            stats = self.evaluate(num_episodes=num_episodes, verbose=False)
            stats['checkpoint_name'] = name
            stats['checkpoint_path'] = path
            all_stats[name] = stats

            print(
                f"✓ {name} 评估完成 | 成功率: {stats['success_rate']:.2%} | "
                f"平均延迟: {stats['avg_delay']:.2f}ms | 平均跳数: {stats['avg_hops']:.2f}"
            )

        self._print_comparison_table(all_stats)
        return all_stats

    def visualize_sample_paths(self, num_samples: int = 3, save_dir: Optional[str] = None):
        visualizer = RoutingVisualizer(self.env)

        for i in range(num_samples):
            self.env.reset()
            obs = self._get_obs()
            path = [self.env.current_node]
            done = False
            info = {'reason': 'unknown', 'delay': 0.0, 'hops': 0}

            print(f"\n示例 {i + 1}/{num_samples}")
            print(f"起点: {self.env.source}, 终点: {self.env.destination}")
            print(f"业务类型: {self.env.service_class.name}, Deadline: {self.env.deadline}ms")
            print('-' * 60)

            if self.enable_multi_path:
                candidates = self.multi_path_router.search_paths(self.env, self.agent)
                if candidates:
                    best = candidates[0]
                    path = list(best.path_nodes)
                    info = {
                        'reason': best.reason,
                        'delay': best.total_delay,
                        'hops': best.hop_count,
                    }
                    done = True
                    print(f"候选路径数: {len(candidates)}")
                    top_show = min(3, len(candidates))
                    for idx, cand in enumerate(candidates[:top_show], 1):
                        print(
                            f"  候选{idx}: score={cand.branch_score:.2f} | delay={cand.total_delay:.2f}ms | "
                            f"hops={cand.hop_count} | reason={cand.reason}"
                        )
                else:
                    print("未生成有效候选路径")
            else:
                while not done and len(path) <= self.env.max_steps + 1:
                    action = self.agent.select_action(obs, training=False)
                    _, reward, done, info = self.env.step(action, return_state=False)
                    path.append(self.env.current_node)

                    print(
                        f"步 {len(path) - 1}: 节点 {path[-2]} -> {path[-1]} | "
                        f"奖励: {reward:.2f} | 累积延迟: {info.get('delay', 0.0):.2f}ms"
                    )

                    if not done:
                        obs = self._get_obs()

            print('-' * 60)
            print(f"终止原因: {info.get('reason', 'unknown')}")
            print(f"总跳数: {info.get('hops', 0)}")
            print(f"总延迟: {info.get('delay', 0.0):.2f}ms")
            print(f"完整路径: {path}")

            sample_dir = None
            if save_dir:
                sample_dir = os.path.join(save_dir, f'sample_{i + 1}')
                os.makedirs(sample_dir, exist_ok=True)

            visualizer.visualize_topology(
                save_path=os.path.join(sample_dir, 'topology.png') if sample_dir else None
            )
            visualizer.visualize_path(
                path,
                save_path=os.path.join(sample_dir, 'path.png') if sample_dir else None,
            )

    def _print_multi_service_comparison(self, all_results: Dict[str, Dict[str, float]]):
        print("\n" + "=" * 80)
        print(" " * 26 + "多业务类型对比结果")
        print("=" * 80 + "\n")

        headers = ["业务类型", "成功率", "按时率", "平均延迟(ms)", "平均跳数"]
        table_data = []
        for service_name, stats in all_results.items():
            table_data.append([
                service_name,
                f"{stats['success_rate']:.2%}",
                f"{stats['on_time_rate']:.2%}",
                f"{stats['avg_delay']:.2f}",
                f"{stats['avg_hops']:.2f}",
            ])

        print(tabulate(table_data, headers=headers, tablefmt="grid"))
        print("\n" + "=" * 80 + "\n")

    def _print_comparison_table(self, all_stats: Dict[str, Dict[str, float]]):
        if not all_stats:
            print("\n❌ 没有可用于对比的有效checkpoint")
            return

        print("\n" + "=" * 80)
        print(" " * 28 + "GNN模型对比表")
        print("=" * 80 + "\n")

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

        best_success = max(all_stats.items(), key=lambda x: x[1]['success_rate'])
        best_delay = min(all_stats.items(), key=lambda x: x[1]['avg_delay'])
        best_hops = min(all_stats.items(), key=lambda x: x[1]['avg_hops'])

        print("\n【最优模型】")
        print(f"  🏆 最高成功率: {best_success[0]} ({best_success[1]['success_rate']:.2%})")
        print(f"  ⚡ 最低延迟:   {best_delay[0]} ({best_delay[1]['avg_delay']:.2f}ms)")
        print(f"  🎯 最少跳数:   {best_hops[0]} ({best_hops[1]['avg_hops']:.2f})")
        print("\n" + "=" * 80 + "\n")

    def _calculate_statistics(self, results: Dict, num_episodes: int) -> Dict[str, float]:
        stats = {
            'num_episodes': num_episodes,
            'success_rate': results['success'] / num_episodes,
            'on_time_rate': results['on_time'] / num_episodes,
            'timeout_rate': results['timeout'] / num_episodes,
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
            'reason_counts': dict(results.get('reason_counts', {})),
        }
        if results.get('candidate_counts'):
            stats['avg_candidate_paths'] = float(np.mean(results['candidate_counts']))
            stats['std_candidate_paths'] = float(np.std(results['candidate_counts']))
        if results.get('best_path_scores'):
            stats['avg_best_path_score'] = float(np.mean(results['best_path_scores']))
            stats['std_best_path_score'] = float(np.std(results['best_path_scores']))
        return stats

    def _print_results(self, stats: Dict[str, float]):
        print("\n" + "=" * 80)
        print(" " * 26 + "TS-GNN-Router评估结果")
        print("=" * 80)

        print("\n【基本信息】")
        print(f"  测试轮数: {stats['num_episodes']}")
        print(f"  业务类型: {self.env_config['service_class'].name}")
        print(f"  时间限制: {self.env_config['deadline']} ms")
        print(f"  路由模式: {'多路径(Beam Search)' if self.enable_multi_path else '单路径'}")

        print("\n【成功率指标】")
        table_data = [
            ["总成功率", f"{stats['success_rate']:.2%}"],
            ["按时到达率", f"{stats['on_time_rate']:.2%}"],
            ["超时到达率", f"{stats['timeout_rate']:.2%}"],
            ["失败率", f"{stats['failure_rate']:.2%}"],
        ]
        print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))

        reason_counts = stats.get('reason_counts', {})
        if reason_counts:
            print("\n【终止原因分布】")
            reason_table = []
            for reason, count in sorted(reason_counts.items(), key=lambda x: x[1], reverse=True):
                ratio = count / max(stats['num_episodes'], 1)
                reason_table.append([reason, count, f"{ratio:.2%}"])
            print(tabulate(reason_table, headers=["原因", "次数", "占比"], tablefmt="grid"))

            max_steps_ratio = reason_counts.get('max_steps', 0) / max(stats['num_episodes'], 1)
            print(f"  提示: max_steps占比 = {max_steps_ratio:.2%}（该值高通常表示存在回摆或长路径问题）")

        if self.enable_multi_path:
            print("\n【多路径指标】")
            table_data = [
                ["平均候选路径数", f"{stats.get('avg_candidate_paths', 0.0):.2f} ± {stats.get('std_candidate_paths', 0.0):.2f}"],
                ["最优候选路径评分", f"{stats.get('avg_best_path_score', 0.0):.2f} ± {stats.get('std_best_path_score', 0.0):.2f}"],
                ["Beam Width", f"{self.beam_width}"],
                ["Top-K", f"{self.topk_paths}"],
            ]
            print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))

        print("\n【性能指标】")
        table_data = [
            ["平均奖励", f"{stats['avg_reward']:.2f} ± {stats['std_reward']:.2f}"],
            ["平均延迟", f"{stats['avg_delay']:.2f} ± {stats['std_delay']:.2f} ms"],
            ["延迟范围", f"{stats['min_delay']:.2f} ~ {stats['max_delay']:.2f} ms"],
            ["平均跳数", f"{stats['avg_hops']:.2f} ± {stats['std_hops']:.2f}"],
            ["跳数范围", f"{stats['min_hops']:.0f} ~ {stats['max_hops']:.0f}"],
        ]
        print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))

        topology_stats = stats.get('topology_stats')
        if topology_stats:
            print("\n【拓扑初始化统计】")
            table_data = [
                ["单次随机可达率", f"{topology_stats['single_shot_connectivity_rate']:.2%}"],
                ["重试后可达率", f"{topology_stats['retry_connected_rate']:.2%}"],
                ["平均初始化尝试次数", f"{topology_stats['avg_init_attempts']:.2f}"],
                ["保底触发率", f"{topology_stats['fallback_rate']:.2%}"],
                ["强保底触发率", f"{topology_stats['fallback_compact_rate']:.2%}"],
            ]
            print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))

        topology_only_stats = stats.get('topology_only_stats')
        if topology_only_stats:
            initial_connectivity_rate = topology_only_stats['initial_connectivity_rate']
            success_rate = stats['success_rate']
            mode_success_label = '严格随机拓扑成功率' if self.strict_realistic_eval else '连通筛选模式成功率'
            lower_bound_label = '初始无路导致的失败下限' if self.strict_realistic_eval else '单次随机无路比例(仅参考)'
            print("\n【可达性解释指标】")
            table_data = [
                ["独立单次初始连通率", f"{initial_connectivity_rate:.2%}"],
                [mode_success_label, f"{success_rate:.2%}"],
                [lower_bound_label, f"{(1.0 - initial_connectivity_rate):.2%}"],
                ["连通率与成功率差值", f"{(initial_connectivity_rate - success_rate):.2%}"],
            ]
            print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))
        frer_flow_stats = stats.get('frer_flow_stats')
        if frer_flow_stats:
            print("\n【FRER流级指标】")
            table_data = [
                ["流数量", f"{frer_flow_stats['flow_count']}"],
                ["流成功率", f"{frer_flow_stats['success_flow_rate']:.2%}"],
                ["复制率", f"{frer_flow_stats['replication_rate']:.2%}"],
                ["平均可靠性", f"{frer_flow_stats['avg_reliability']:.4f}"],
                ["平均时隙代价", f"{frer_flow_stats['avg_slot_cost']:.2f}"],
                ["DSR", f"{frer_flow_stats['deadline_satisfaction_ratio']:.2%}"],
                ["PDR", f"{frer_flow_stats['packet_delivery_ratio']:.2%}"],
                ["RU", f"{frer_flow_stats['resource_utilization']:.2%}"],
                ["重复消除率", f"{frer_flow_stats['duplicate_elimination_rate']:.2%}"],
                ["平均等待时延", f"{frer_flow_stats['avg_waiting_delay']:.2f} ms"],
            ]
            print(tabulate(table_data, headers=["指标", "数值"], tablefmt="grid"))
        print("\n" + "=" * 80 + "\n")


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_experiment_dir = find_latest_experiment(script_dir)

    # ========================================
    # 【快速配置区】在此修改默认检查点路径和评估参数
    # ========================================
    # 提示：如果你想像旧版 evaluate.py 一样使用，只改 EXPERIMENT_DIR 这一处即可
    EXPERIMENT_DIR = os.path.join(
        os.path.dirname(__file__),
        'experiments',
        'ts_gnn_router_20260624_182108'  # 旧主模型：在可达拓扑条件下表现更稳，作为默认评估对象
    )

    # 若保留为默认占位名，则自动回退到最新实验目录
    if os.path.basename(EXPERIMENT_DIR) == 'ts_gnn_router_20260310_000000' and default_experiment_dir:
        EXPERIMENT_DIR = default_experiment_dir
    
    #false单模型评估，true多模型对比评估
    ENABLE_COMPARE_MODE = False

    DEFAULT_CHECKPOINT = f"{EXPERIMENT_DIR}/checkpoints/final_model.pth" if EXPERIMENT_DIR else None
    CHECKPOINTS_TO_COMPARE = {
        'Final Model': f"{EXPERIMENT_DIR}/checkpoints/final_model.pth" if EXPERIMENT_DIR else '',
        'Best Model': f"{EXPERIMENT_DIR}/checkpoints/best_model.pth" if EXPERIMENT_DIR else '',
        'Episode 1900': f"{EXPERIMENT_DIR}/checkpoints/episode_1900.pth" if EXPERIMENT_DIR else '',
        'Episode 1700': f"{EXPERIMENT_DIR}/checkpoints/episode_1700.pth" if EXPERIMENT_DIR else '',
        'Episode 1500': f"{EXPERIMENT_DIR}/checkpoints/episode_1500.pth" if EXPERIMENT_DIR else '',
    }
    DEFAULT_CONFIG = f"{EXPERIMENT_DIR}/config.json" if EXPERIMENT_DIR else None
    DEFAULT_EPISODES = 100
    ENABLE_MULTI_SERVICE = False
    ENABLE_VISUALIZE = True
    ENABLE_MULTI_PATH_MODE = True
    MULTI_PATH_BEAM_WIDTH = 3
    MULTI_PATH_TOPK_PATHS = 5
    FRER_FLOW_COUNT = 3
    DEFAULT_SAVE_DIR = os.path.join(
        script_dir,
        'runs',
        'visualize_gnn',
        datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    )
    # ========================================

    parser = argparse.ArgumentParser(description='评估TS-GNN-Router模型')
    parser.add_argument('--checkpoint', type=str, default=DEFAULT_CHECKPOINT,
                        help='GNN模型检查点路径')
    parser.add_argument('--config', type=str, default=DEFAULT_CONFIG,
                        help='配置文件路径')
    parser.add_argument('--episodes', type=int, default=DEFAULT_EPISODES,
                        help='评估轮数')
    parser.add_argument('--multi-service', action='store_true', default=ENABLE_MULTI_SERVICE,
                        help='是否测试多业务类型')
    parser.add_argument('--visualize', action='store_true', default=ENABLE_VISUALIZE,
                        help='是否可视化示例路径')
    parser.add_argument('--save-dir', type=str, default=DEFAULT_SAVE_DIR,
                        help='可视化结果保存目录')
    parser.add_argument('--legacy-connected-eval', action='store_true', default=True, # TRUE 使用多次随机到连通
                        help='使用旧评估逻辑：重采样直到连通，并允许保底拓扑')
    parser.add_argument('--multi-path', action='store_true', default=ENABLE_MULTI_PATH_MODE,# TRUE 启用多路径评估，FALSE使用单路径评估
                        help='启用多路径(Beam Search)评估')
    parser.add_argument('--beam-width', type=int, default=MULTI_PATH_BEAM_WIDTH, 
                        help='多路径Beam宽度')
    parser.add_argument('--topk-paths', type=int, default=MULTI_PATH_TOPK_PATHS,
                        help='保留候选路径数量')
    parser.add_argument('--frer-flow-count', type=int, default=FRER_FLOW_COUNT,
                        help='每个评估episode生成的业务流数量')
    args = parser.parse_args()

    if ENABLE_COMPARE_MODE:
        valid_checkpoints = {
            name: path for name, path in CHECKPOINTS_TO_COMPARE.items() if path and os.path.exists(path)
        }
        if not valid_checkpoints:
            raise FileNotFoundError('没有有效的checkpoint可用于对比，请检查 CHECKPOINTS_TO_COMPARE')

        first_checkpoint = list(valid_checkpoints.values())[0]
        evaluator = GNNModelEvaluator(
            first_checkpoint,
            args.config,
            strict_realistic_eval=not args.legacy_connected_eval,
            enable_multi_path=args.multi_path,
            beam_width=args.beam_width,
            topk_paths=args.topk_paths,
            frer_flow_count=args.frer_flow_count,
        )
        evaluator.compare_checkpoints(valid_checkpoints, num_episodes=args.episodes)

        if args.visualize:
            os.makedirs(args.save_dir, exist_ok=True)
            first_name = next(iter(valid_checkpoints.keys()))
            evaluator.agent.load(valid_checkpoints[first_name])
            evaluator.visualize_sample_paths(save_dir=args.save_dir)
    else:
        if not args.checkpoint or not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f'检查点文件不存在: {args.checkpoint}')

        evaluator = GNNModelEvaluator(
            args.checkpoint,
            args.config,
            strict_realistic_eval=not args.legacy_connected_eval,
            enable_multi_path=args.multi_path,
            beam_width=args.beam_width,
            topk_paths=args.topk_paths,
            frer_flow_count=args.frer_flow_count,
        )
        evaluator.evaluate(num_episodes=args.episodes)

        if args.multi_service:
            evaluator.evaluate_multi_service()

        if args.visualize:
            os.makedirs(args.save_dir, exist_ok=True)
            evaluator.visualize_sample_paths(save_dir=args.save_dir)
