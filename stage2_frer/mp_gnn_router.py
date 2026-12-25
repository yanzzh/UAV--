"""
多路径版 TS-GNN 路由推理器（Beam Search）

用途：
- 复用现有单路径 TS-GNN 模型的逐跳 Q 值能力
- 在推理阶段生成多条候选路径
- 按路径级评分选出最终最优路径
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from common.flow import Flow
from stage2_frer.frer_manager import FRERDecision, FRERManager
from stage2_frer.scheduler import SlotAllocation, SlotScheduler
from stage1_routing.ts_gnn_router import TSGNNRouterAgent


@dataclass
class PathBranch:
    path_nodes: List[int]
    actions: List[int]
    total_reward: float
    total_delay: float
    hop_count: int
    avg_link_quality: float
    avg_next_queue: float
    done: bool
    reason: str
    branch_score: float
    snapshot: Dict


class MultiPathGNNRouter:
    """基于 Beam Search 的候选多路径生成器。"""

    def __init__(self,
                 beam_width: int = 3,
                 topk_paths: int = 5,
                 max_steps: Optional[int] = None,
                 score_weights: Optional[Dict[str, float]] = None,
                 slot_config: Optional[Dict[str, float]] = None):
        self.beam_width = max(1, int(beam_width))
        self.topk_paths = max(1, int(topk_paths))
        self.max_steps = max_steps
        self.score_weights = score_weights or {
            'success_bonus': 80.0,
            'on_time_bonus': 40.0,
            'reward': 1.0,
            'delay': 0.18,
            'hop': 2.2,
            'queue': 1.2,
            'link_quality': 10.0,
        }
        self.slot_config = {
            'slots_per_frame': 64,
            'slot_duration_ms': 1.0,
            'slot_capacity_bits': 12000,
            'guard_slots': 0,
        }
        if slot_config:
            self.slot_config.update(slot_config)
        self.frer_manager = FRERManager(max_replication_degree=2)
        self.slot_scheduler = SlotScheduler(
            num_slots=int(self.slot_config['slots_per_frame']),
            slot_duration_ms=float(self.slot_config['slot_duration_ms']),
            slot_capacity_bits=int(self.slot_config['slot_capacity_bits']),
            guard_slots=int(self.slot_config['guard_slots']),
        )

    def _rank_final_path(self, branch: PathBranch, deadline: float, destination: int) -> float:
        """路径级最终评分（用于输出最优路径）。"""
        w = self.score_weights
        is_success = int(branch.reason in ['success', 'timeout_success'])
        is_on_time = int(branch.reason == 'success')

        score = 0.0
        score += w['success_bonus'] * is_success
        score += w['on_time_bonus'] * is_on_time
        score += w['reward'] * branch.total_reward
        score += w['link_quality'] * float(np.clip(branch.avg_link_quality, 0.0, 1.0))

        score -= w['delay'] * branch.total_delay
        score -= w['hop'] * branch.hop_count
        score -= w['queue'] * float(np.clip(branch.avg_next_queue, 0.0, 1.0))

        if branch.path_nodes and branch.path_nodes[-1] == destination and branch.total_delay <= deadline:
            score += 8.0
        return float(score)

    def _rank_partial_branch(self, branch: PathBranch, deadline: float) -> float:
        """Beam 过程中的中间分支评分（用于保留扩展分支）。"""
        remaining_ratio = (deadline - branch.total_delay) / max(deadline, 1e-6)
        return float(
            0.8 * branch.total_reward
            + 12.0 * np.clip(remaining_ratio, -1.0, 1.0)
            + 6.0 * np.clip(branch.avg_link_quality, 0.0, 1.0)
            - 0.15 * branch.total_delay
            - 1.8 * branch.hop_count
            - 0.8 * np.clip(branch.avg_next_queue, 0.0, 1.0)
        )

    @staticmethod
    def _safe_mean(values: List[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    def search_paths(self, env: EnhancedRoutingEnv, agent: TSGNNRouterAgent) -> List[PathBranch]:
        """生成候选路径，返回按最终评分排序后的前 topk_paths 条路径。"""
        if self.max_steps is None:
            max_steps = env.max_steps
        else:
            max_steps = max(1, int(self.max_steps))

        root_snapshot = env.get_snapshot()
        root_branch = PathBranch(
            path_nodes=[env.current_node],
            actions=[],
            total_reward=0.0,
            total_delay=0.0,
            hop_count=0,
            avg_link_quality=0.0,
            avg_next_queue=0.0,
            done=False,
            reason='ongoing',
            branch_score=0.0,
            snapshot=root_snapshot,
        )

        active_branches: List[PathBranch] = [root_branch]
        finished_branches: List[PathBranch] = []

        for _ in range(max_steps):
            next_active: List[PathBranch] = []

            for branch in active_branches:
                if branch.done:
                    finished_branches.append(branch)
                    continue

                env.load_snapshot(branch.snapshot)
                obs = env.prepare_decision_observation()
                q_values = agent.predict_q_values(obs)

                valid_actions = np.where(obs['candidate_mask'] > 0)[0]
                if len(valid_actions) == 0:
                    # 无可行动作，记录为完成分支
                    dead_branch = PathBranch(
                        path_nodes=list(branch.path_nodes),
                        actions=list(branch.actions),
                        total_reward=branch.total_reward,
                        total_delay=branch.total_delay,
                        hop_count=branch.hop_count,
                        avg_link_quality=branch.avg_link_quality,
                        avg_next_queue=branch.avg_next_queue,
                        done=True,
                        reason='no_valid_action',
                        branch_score=branch.branch_score,
                        snapshot=env.get_snapshot(),
                    )
                    finished_branches.append(dead_branch)
                    continue

                ranked_actions = sorted(valid_actions.tolist(), key=lambda a: q_values[a], reverse=True)
                expand_actions = ranked_actions[:self.beam_width]

                for action in expand_actions:
                    env.load_snapshot(branch.snapshot)
                    _, reward, done, info = env.step(int(action), return_state=False)

                    link_quality = float(info.get('link_quality', 0.0))
                    next_queue = float(info.get('next_node_queue', 0.0))

                    lq_hist = [branch.avg_link_quality] * max(branch.hop_count, 0)
                    nq_hist = [branch.avg_next_queue] * max(branch.hop_count, 0)
                    lq_hist.append(link_quality)
                    nq_hist.append(next_queue)

                    new_branch = PathBranch(
                        path_nodes=branch.path_nodes + [env.current_node],
                        actions=branch.actions + [int(action)],
                        total_reward=branch.total_reward + float(reward),
                        total_delay=float(info.get('delay', branch.total_delay)),
                        hop_count=int(info.get('hops', branch.hop_count + 1)),
                        avg_link_quality=self._safe_mean(lq_hist),
                        avg_next_queue=self._safe_mean(nq_hist),
                        done=bool(done),
                        reason=str(info.get('reason', 'ongoing')),
                        branch_score=0.0,
                        snapshot=env.get_snapshot(),
                    )
                    new_branch.branch_score = self._rank_partial_branch(new_branch, deadline=env.deadline)

                    if new_branch.done:
                        finished_branches.append(new_branch)
                    else:
                        next_active.append(new_branch)

            if not next_active:
                break

            next_active.sort(key=lambda b: b.branch_score, reverse=True)
            active_branches = next_active[:self.beam_width]

        for branch in active_branches:
            if not branch.done:
                branch.done = True
                branch.reason = 'max_steps'
            finished_branches.append(branch)

        # 最终路径级打分
        for branch in finished_branches:
            branch.branch_score = self._rank_final_path(
                branch,
                deadline=env.deadline,
                destination=env.destination,
            )

        finished_branches.sort(key=lambda b: b.branch_score, reverse=True)
        return finished_branches[:self.topk_paths]

    def select_best_path(self, env: EnhancedRoutingEnv, agent: TSGNNRouterAgent) -> Optional[PathBranch]:
        paths = self.search_paths(env, agent)
        return paths[0] if paths else None

    @staticmethod
    def _intermediate_nodes(branch: PathBranch) -> set:
        """返回路径的中间节点集合，忽略源节点和终点。"""
        if len(branch.path_nodes) <= 2:
            return set()
        return set(branch.path_nodes[1:-1])

    def select_diverse_paths(self, paths: List[PathBranch], max_paths: int = 2) -> List[PathBranch]:
        """从候选路径中选择尽量不相交的路径集合。"""
        if not paths:
            return []

        max_paths = max(1, int(max_paths))
        selected: List[PathBranch] = [paths[0]]

        if max_paths == 1:
            return selected

        selected_nodes = [self._intermediate_nodes(paths[0])]
        remaining = list(paths[1:])

        while remaining and len(selected) < max_paths:
            best_idx = 0
            best_overlap = float('inf')

            for idx, candidate in enumerate(remaining):
                cand_nodes = self._intermediate_nodes(candidate)
                overlap_score = 0.0
                for chosen_nodes in selected_nodes:
                    union_nodes = cand_nodes | chosen_nodes
                    if not union_nodes:
                        continue
                    overlap_score += len(cand_nodes & chosen_nodes) / len(union_nodes)

                overlap_score /= max(len(selected_nodes), 1)
                if overlap_score < best_overlap:
                    best_overlap = overlap_score
                    best_idx = idx

            selected.append(remaining.pop(best_idx))
            selected_nodes.append(self._intermediate_nodes(selected[-1]))

        return selected

    @staticmethod
    def _path_edges(path_nodes: List[int]) -> List[Tuple[int, int]]:
        return [(path_nodes[i], path_nodes[i + 1]) for i in range(len(path_nodes) - 1)]

    @staticmethod
    def _link_key(u: int, v: int) -> Tuple[int, int]:
        return (u, v) if u <= v else (v, u)

    @staticmethod
    def _path_is_simple(path: PathBranch) -> bool:
        return len(path.path_nodes) == len(set(path.path_nodes))

    def _path_is_static_valid(self,
                              env: EnhancedRoutingEnv,
                              path: PathBranch,
                              require_simple: bool = True) -> bool:
        nodes = list(path.path_nodes)
        if len(nodes) < 2:
            return False
        if require_simple and len(nodes) != len(set(nodes)):
            return False
        if getattr(env, "_connectivity_mask", None) is None:
            env._refresh_topology_cache()
        return all(bool(env._connectivity_mask[int(u), int(v)]) for u, v in zip(nodes[:-1], nodes[1:]))

    def _shortest_static_branch(self,
                                env: EnhancedRoutingEnv,
                                source: int,
                                destination: int) -> Optional[PathBranch]:
        try:
            graph = self.frer_manager.build_graph_from_env(env)
            nodes = nx.shortest_path(graph, int(source), int(destination), weight="weight")
        except (nx.NetworkXNoPath, nx.NodeNotFound, nx.NetworkXError):
            return None
        return self._branch_from_node_path(env, list(nodes), reason="success")

    def _estimate_path_reliability(self, env: EnhancedRoutingEnv, branch: PathBranch) -> float:
        return self.frer_manager.estimate_path_reliability(env, branch)

    @staticmethod
    def _combine_reliabilities(reliabilities: List[float]) -> float:
        return FRERManager.combine_reliabilities(reliabilities)

    def _rank_backup_paths(self,
                           env: EnhancedRoutingEnv,
                           primary: PathBranch,
                           candidates: List[PathBranch]) -> List[PathBranch]:
        return self.frer_manager.rank_backup_paths(env, primary, candidates)

    def _branch_from_node_path(self, env: EnhancedRoutingEnv, nodes: List[int], reason: str = "success") -> Optional[PathBranch]:
        if len(nodes) < 2:
            return None

        total_delay = 0.0
        link_scores: List[float] = []
        queue_values: List[float] = []
        for u, v in zip(nodes[:-1], nodes[1:]):
            link_quality = env._estimate_link_quality_deterministic(u, v)
            total_delay += float(link_quality.delay)
            link_scores.append(float(link_quality.get_score()))
            if getattr(env, "node_queue", None) is not None:
                queue_values.append(float(env.node_queue[v]) / max(float(env.queue_state_norm), 1e-6))

        branch = PathBranch(
            path_nodes=list(nodes),
            actions=[],
            total_reward=0.0,
            total_delay=float(total_delay),
            hop_count=max(len(nodes) - 1, 0),
            avg_link_quality=self._safe_mean(link_scores),
            avg_next_queue=self._safe_mean(queue_values),
            done=True,
            reason=reason if total_delay <= env.deadline else "timeout_success",
            branch_score=0.0,
            snapshot=env.get_snapshot(),
        )
        branch.branch_score = self._rank_final_path(branch, deadline=env.deadline, destination=env.destination)
        return branch

    def _generate_topology_backup_branches(self,
                                           env: EnhancedRoutingEnv,
                                           primary: PathBranch,
                                           k: Optional[int] = None) -> List[PathBranch]:
        backup_nodes_list = self.frer_manager.get_backup_paths(
            env,
            primary,
            k=k or max(self.topk_paths, 3),
            source=primary.path_nodes[0],
            destination=primary.path_nodes[-1],
            avoid_primary_edges=True,
        )
        backup_branches: List[PathBranch] = []
        for nodes in backup_nodes_list:
            branch = self._branch_from_node_path(env, nodes)
            if branch is not None:
                backup_branches.append(branch)
        return backup_branches

    @staticmethod
    def _dedupe_paths(paths: List[PathBranch]) -> List[PathBranch]:
        seen = set()
        unique_paths: List[PathBranch] = []
        for path in paths:
            key = tuple(path.path_nodes)
            if key in seen:
                continue
            seen.add(key)
            unique_paths.append(path)
        return unique_paths

    def allocate_slots_for_paths(self,
                                 paths: List[PathBranch],
                                 flow: Flow,
                                 existing_schedule: Optional[Dict[Tuple[int, int], set]] = None
                                 ) -> Tuple[List[SlotAllocation], Dict[Tuple[int, int], set]]:
        return self.slot_scheduler.allocate_path_slots(paths, flow, existing_schedule=existing_schedule)

    def plan_flow_frer(self,
                       env: EnhancedRoutingEnv,
                       agent: TSGNNRouterAgent,
                       flow: Flow,
                       existing_schedule: Optional[Dict[Tuple[int, int], set]] = None,
                       candidates: Optional[List[PathBranch]] = None) -> FRERDecision:
        original_snapshot = env.get_snapshot()
        original_source = env.source
        original_destination = env.destination
        try:
            if flow.source != env.source or flow.destination != env.destination:
                env.source = int(flow.source)
                env.destination = int(flow.destination)
                env.current_node = int(flow.source)
            if flow.deadline_ms is not None:
                env.deadline = float(flow.deadline_ms)

            frer_snapshot = env.get_snapshot()
            candidates = candidates if candidates is not None else self.search_paths(env, agent)
            env.load_snapshot(frer_snapshot)
            successful_candidates = [p for p in candidates if p.reason in ['success', 'timeout_success']]
            static_successful_candidates = [
                p for p in successful_candidates
                if self._path_is_static_valid(env, p, require_simple=True)
            ]

            primary_source = "gnn_static"
            primary = static_successful_candidates[0] if static_successful_candidates else None
            if primary is None:
                primary = self._shortest_static_branch(env, flow.source, flow.destination)
                primary_source = "topology_static_fallback"

            if primary is None:
                return FRERDecision(
                    flow=flow,
                    should_replicate=False,
                    primary_path=None,
                    backup_paths=[],
                    selected_paths=[],
                    allocations=[],
                    reliability_estimate=0.0,
                    resource_cost_slots=0,
                    deadline_feasible=False,
                    reason='no_static_path',
                    metadata={
                        'candidate_count': len(candidates),
                        'successful_candidate_count': len(successful_candidates),
                        'static_successful_candidate_count': len(static_successful_candidates),
                    },
                )

            topology_backups = self._generate_topology_backup_branches(env, primary, k=max(self.topk_paths, 3))
            static_gnn_backups = [
                p for p in static_successful_candidates
                if p.path_nodes != primary.path_nodes
            ]
            frer_candidates = self._dedupe_paths([primary] + topology_backups + static_gnn_backups)
            selected_paths, selected_reliabilities, reason = self.frer_manager.select_replica_paths(
                env,
                flow,
                primary,
                frer_candidates,
            )
            primary_reliability = selected_reliabilities[0] if selected_reliabilities else 0.0

            allocations, updated_schedule = self.allocate_slots_for_paths(
                selected_paths,
                flow,
                existing_schedule=existing_schedule,
            )
            feasible_paths = [
                path for path, allocation in zip(selected_paths, allocations)
                if allocation.feasible
            ]
            feasible_reliabilities = [
                reliability for reliability, allocation in zip(selected_reliabilities, allocations)
                if allocation.feasible
            ]

            if not feasible_paths:
                selected_paths = [primary]
                selected_reliabilities = [primary_reliability]
                allocations, updated_schedule = self.allocate_slots_for_paths(
                    selected_paths,
                    flow,
                    existing_schedule=existing_schedule,
                )
                feasible_paths = [
                    path for path, allocation in zip(selected_paths, allocations)
                    if allocation.feasible
                ]
                feasible_reliabilities = [
                    reliability for reliability, allocation in zip(selected_reliabilities, allocations)
                    if allocation.feasible
                ]
                reason = 'fallback_to_primary_due_to_slots'

            reliability_estimate = self._combine_reliabilities(feasible_reliabilities)
            resource_cost_slots = int(sum(a.slot_count for a in allocations if a.feasible))
            deadline = float(flow.deadline_ms if flow.deadline_ms is not None else env.deadline)
            deadline_feasible = any(
                allocation.feasible and path.total_delay + allocation.finish_time_ms <= deadline
                for path, allocation in zip(selected_paths, allocations)
            )

            if reliability_estimate < flow.reliability_target and len(selected_paths) > 1:
                reason = 'replication_limited_by_candidates_or_slots'
            elif len(selected_paths) == 1 and primary_reliability < flow.reliability_target:
                reason = 'primary_only_below_target'

            return FRERDecision(
                flow=flow,
                should_replicate=len(selected_paths) > 1,
                primary_path=primary,
                backup_paths=selected_paths[1:],
                selected_paths=selected_paths,
                allocations=allocations,
                reliability_estimate=float(reliability_estimate),
                resource_cost_slots=resource_cost_slots,
                deadline_feasible=bool(deadline_feasible),
                reason=reason,
                metadata={
                    'candidate_count': len(candidates),
                    'successful_candidate_count': len(successful_candidates),
                    'static_successful_candidate_count': len(static_successful_candidates),
                    'topology_backup_count': len(topology_backups),
                    'primary_source': primary_source,
                    'primary_reliability': float(primary_reliability),
                    'selected_reliabilities': [float(r) for r in selected_reliabilities],
                    'selected_overlap_metrics': [
                        self.frer_manager.overlap_metrics(primary, path)
                        for path in selected_paths
                    ],
                    'schedule': updated_schedule,
                },
            )
        finally:
            env.source = original_source
            env.destination = original_destination
            env.load_snapshot(original_snapshot)

    def evaluate_multi_path_replication(self,
                                      env: EnhancedRoutingEnv,
                                      agent: TSGNNRouterAgent,
                                      replication_degree: int = 2,
                                      strategy: str = 'concurrent') -> Dict[str, object]:
        """评估多路径机制。

        strategy:
            - concurrent: 并发冗余传输，任一路径成功即判定成功，时延取最先到达者
            - hot_standby: 主备切换，优先使用第一条路径，失败时回退到备用路径
            - best_path: 与单路径等价，仅返回最优候选
        """
        strategy = str(strategy).lower()
        candidates = self.search_paths(env, agent)
        if not candidates:
            return {
                'path': [env.current_node],
                'candidate_count': 0,
                'best_path_score': 0.0,
                'total_reward': -20.0,
                'info': {'reason': 'no_path_found', 'delay': 0.0, 'hops': 0, 'link_quality': 0.0},
            }

        if strategy == 'best_path':
            best = candidates[0]
            return {
                'path': list(best.path_nodes),
                'candidate_count': len(candidates),
                'best_path_score': float(best.branch_score),
                'total_reward': float(best.total_reward),
                'info': {
                    'reason': best.reason,
                    'delay': float(best.total_delay),
                    'hops': float(best.hop_count),
                    'link_quality': float(best.avg_link_quality),
                },
            }

        selected_paths = self.select_diverse_paths(candidates, max_paths=replication_degree)
        selected_paths = selected_paths[:max(1, replication_degree)]

        if strategy == 'hot_standby':
            primary = selected_paths[0]
            if primary.reason in ['success', 'timeout_success']:
                chosen = primary
            else:
                success_paths = [p for p in selected_paths[1:] if p.reason in ['success', 'timeout_success']]
                chosen = success_paths[0] if success_paths else primary

            return {
                'path': list(chosen.path_nodes),
                'candidate_count': len(candidates),
                'best_path_score': float(chosen.branch_score),
                'total_reward': float(chosen.total_reward),
                'info': {
                    'reason': chosen.reason,
                    'delay': float(chosen.total_delay),
                    'hops': float(chosen.hop_count),
                    'link_quality': float(chosen.avg_link_quality),
                },
            }

        # 默认：并发冗余传输
        successful_paths = [p for p in selected_paths if p.reason in ['success', 'timeout_success']]
        if successful_paths:
            best_success = min(successful_paths, key=lambda p: p.total_delay)
            on_time_paths = [p for p in successful_paths if p.reason == 'success']
            best_on_time = min(on_time_paths, key=lambda p: p.total_delay) if on_time_paths else None

            chosen = best_on_time if best_on_time is not None else best_success
            reason = 'success' if best_on_time is not None else 'timeout_success'
            return {
                'path': list(chosen.path_nodes),
                'candidate_count': len(candidates),
                'best_path_score': float(chosen.branch_score),
                'total_reward': float(max(p.total_reward for p in successful_paths)),
                'info': {
                    'reason': reason,
                    'delay': float(best_success.total_delay),
                    'hops': float(best_success.hop_count),
                    'link_quality': float(best_success.avg_link_quality),
                    'replicated_paths': len(selected_paths),
                    'successful_copies': len(successful_paths),
                },
            }

        # 没有任一路径成功时，返回得分最高的候选，便于统计失败样本
        best = selected_paths[0]
        return {
            'path': list(best.path_nodes),
            'candidate_count': len(candidates),
            'best_path_score': float(best.branch_score),
            'total_reward': float(best.total_reward),
            'info': {
                'reason': best.reason,
                'delay': float(best.total_delay),
                'hops': float(best.hop_count),
                'link_quality': float(best.avg_link_quality),
                'replicated_paths': len(selected_paths),
                'successful_copies': 0,
            },
        }
