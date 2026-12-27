"""FRER decision logic and duplicate elimination.

FRER = Frame Replication and Elimination for Reliability，即“帧复制与消除”。

本文件提供的是 FRER 的通用管理逻辑：
    - 判断某条业务流是否需要复制；
    - 评估主路径和备用路径的重叠程度；
    - 从候选备用路径里选更可靠、更分散的路径；
    - 估算多副本联合可靠性；
    - 在目的端用 packet_id 做重复包消除。

注意：你当前主线的“局部动态 FRER”主要在 dynamic_frer_simulator.py；
这里的 FRERManager 更像基础工具箱，静态 FRER 和部分评估代码会调用它。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from common.flow import Flow


@dataclass
class FRERDecision:
    """一次 FRER 决策的完整记录。

    它不是只保存 should_replicate，而是把“为什么复制、复制到哪些路径、
    估计可靠性、资源代价、deadline 是否可行”等都打包起来，方便 demo、评估、
    画图和写 JSON trace。

    metadata 使用 field(default_factory=dict)，表示每个 FRERDecision 都会创建自己的新字典。
    如果直接写 metadata: Dict = {}，多个对象会共享同一个字典，这是 Python 常见坑。
    """

    flow: Flow
    should_replicate: bool
    primary_path: Optional[object]
    backup_paths: List[object]
    selected_paths: List[object]
    allocations: List[object]
    reliability_estimate: float
    resource_cost_slots: int
    deadline_feasible: bool
    reason: str
    metadata: Dict[str, object] = field(default_factory=dict)


class FRERManager:
    """FRER 复制决策与消重管理器。

    这里的参数控制“什么时候复制”和“备用路径要多不重叠”：
        reliability_threshold: 低于该可靠性目标时倾向复制；
        link_risk_threshold: 当前链路风险超过该阈值时触发复制；
        deadline_replication_threshold: deadline 很短的业务更倾向复制；
        max_replication_degree: 最大复制度，2 表示最多主路径+1条备份路径；
        max_backup_node_overlap/max_backup_edge_overlap: 控制主备路径分离程度。
    """

    def __init__(self,
                 reliability_threshold: float = 0.98,
                 link_risk_threshold: float = 0.35,
                 deadline_replication_threshold: float = 30.0,
                 high_priority_threshold: int = 3,
                 max_replication_degree: int = 2,
                 max_backup_node_overlap: float = 0.45,
                 max_backup_edge_overlap: float = 0.20,
                 require_distinct_first_hop: bool = True,
                 require_distinct_last_hop: bool = False):
        self.reliability_threshold = float(reliability_threshold)
        self.link_risk_threshold = float(link_risk_threshold)
        self.deadline_replication_threshold = float(deadline_replication_threshold)
        self.high_priority_threshold = int(high_priority_threshold)
        self.max_replication_degree = max(1, int(max_replication_degree))
        self.max_backup_node_overlap = float(np.clip(max_backup_node_overlap, 0.0, 1.0))
        self.max_backup_edge_overlap = float(np.clip(max_backup_edge_overlap, 0.0, 1.0))
        self.require_distinct_first_hop = bool(require_distinct_first_hop)
        self.require_distinct_last_hop = bool(require_distinct_last_hop)
        self.received_packet_ids: set = set()

    @staticmethod
    def _path_nodes(path: Sequence[int] | object) -> List[int]:
        """把不同类型的路径统一转成节点列表。

        Sequence[int] | object 是 Python 3.10 的联合类型写法，表示参数可能是：
            - 普通节点序列，比如 [0, 3, 8]；
            - 带 path_nodes 属性的对象，比如 PathBranch。
        """
        if hasattr(path, "path_nodes"):
            return list(getattr(path, "path_nodes"))
        return list(path)  # type: ignore[arg-type]

    @staticmethod
    def _path_attr(path: Sequence[int] | object, name: str, default: float = 0.0) -> float:
        """安全读取路径对象上的数值属性。

        hasattr 判断对象是否有某个属性，getattr 读取属性值。
        try/except 用来防止属性不是数字时导致整个评估中断。
        """
        if hasattr(path, name):
            try:
                return float(getattr(path, name))
            except (TypeError, ValueError):
                return float(default)
        return float(default)

    @staticmethod
    def _intermediate_nodes(path: Sequence[int] | object) -> set:
        """返回中间节点集合，忽略源节点和目的节点。

        判断主备路径是否“分离”时，中间节点重叠比源/目的重叠更有意义，
        因为主备路径本来就应该共用同一个源和目的。
        """
        nodes = FRERManager._path_nodes(path)
        if len(nodes) <= 2:
            return set()
        return set(nodes[1:-1])

    @staticmethod
    def _path_edges(path: Sequence[int] | object) -> set:
        """返回路径上的无向边集合。

        tuple(sorted((u, v))) 把 (u, v) 和 (v, u) 统一成相同形式。
        """
        nodes = FRERManager._path_nodes(path)
        return {
            tuple(sorted((u, v)))
            for u, v in zip(nodes[:-1], nodes[1:])
        }

    @staticmethod
    def _first_hop(path: Sequence[int] | object) -> Optional[Tuple[int, int]]:
        """返回路径第一跳链路，用于要求主备路径第一跳不同。"""
        nodes = FRERManager._path_nodes(path)
        if len(nodes) < 2:
            return None
        return tuple(sorted((int(nodes[0]), int(nodes[1]))))

    @staticmethod
    def _last_hop(path: Sequence[int] | object) -> Optional[Tuple[int, int]]:
        """返回路径最后一跳链路，用于可选地要求汇入目的端前也不同。"""
        nodes = FRERManager._path_nodes(path)
        if len(nodes) < 2:
            return None
        return tuple(sorted((int(nodes[-2]), int(nodes[-1]))))

    @staticmethod
    def _overlap_ratio(base_items: set, candidate_items: set) -> float:
        """计算两个集合的 Jaccard 重叠率。

        公式是 |A ∩ B| / |A ∪ B|。
        值越大，说明主备路径越像，FRER 的冗余收益越差。
        """
        if not base_items and not candidate_items:
            return 0.0
        union_items = base_items | candidate_items
        if not union_items:
            return 0.0
        return len(base_items & candidate_items) / len(union_items)

    def overlap_metrics(self, primary_path: Sequence[int] | object, backup_path: Sequence[int] | object) -> Dict[str, float]:
        """计算主路径和备用路径的重叠指标。"""
        primary_nodes = self._intermediate_nodes(primary_path)
        backup_nodes = self._intermediate_nodes(backup_path)
        primary_edges = self._path_edges(primary_path)
        backup_edges = self._path_edges(backup_path)
        return {
            "node_overlap": self._overlap_ratio(primary_nodes, backup_nodes),
            "edge_overlap": self._overlap_ratio(primary_edges, backup_edges),
            "same_first_hop": float(self._first_hop(primary_path) == self._first_hop(backup_path)),
            "same_last_hop": float(self._last_hop(primary_path) == self._last_hop(backup_path)),
        }

    def is_valid_backup_path(self, primary_path: Sequence[int] | object, backup_path: Sequence[int] | object) -> bool:
        """判断某条备用路径是否合格。

        合格的备用路径不应和主路径完全相同，也不应有过高的节点/边重叠。
        如果 require_distinct_first_hop=True，还要求主备路径第一跳不同，
        这样可以避免复制后两个副本一开始就经过同一条高风险链路。
        """
        if self._path_nodes(backup_path) == self._path_nodes(primary_path):
            return False

        metrics = self.overlap_metrics(primary_path, backup_path)
        if metrics["edge_overlap"] > self.max_backup_edge_overlap:
            return False
        if metrics["node_overlap"] > self.max_backup_node_overlap:
            return False
        if self.require_distinct_first_hop and bool(metrics["same_first_hop"]):
            return False
        if self.require_distinct_last_hop and bool(metrics["same_last_hop"]):
            return False
        return True

    def reset_received_packets(self) -> None:
        """清空目的端已接收 packet_id 集合。

        每次新实验或新 episode 开始时调用，避免历史包影响当前包的消重判断。
        """
        self.received_packet_ids.clear()

    def accept_packet(self, packet_id: object) -> bool:
        """目的端重复包消除逻辑。

        第一个到达的 packet_id 被接受并记录；
        后续相同 packet_id 的副本会返回 False，表示 DROP_DUPLICATE。
        """
        if packet_id in self.received_packet_ids:
            return False
        self.received_packet_ids.add(packet_id)
        return True

    def need_replication(self, flow: Flow, link_risk: Optional[float] = None) -> bool:
        """判断是否需要复制。

        当前规则是启发式的：
            - deadline 很短，复制；
            - priority 很高，复制；
            - 当前链路风险超过阈值，复制；
            - control/telemetry 且优先级不低，也倾向复制。

        你的局部动态 FRER 会把“下一跳链路风险”作为 link_risk 传入。
        """
        if flow.deadline <= self.deadline_replication_threshold:
            return True
        if flow.priority >= self.high_priority_threshold:
            return True
        if link_risk is not None and link_risk >= self.link_risk_threshold:
            return True
        return flow.flow_type in {"control", "telemetry"} and flow.priority >= 2

    def build_graph_from_env(self, env) -> nx.Graph:
        """从环境当前拓扑构建 networkx 图。

        networkx 图主要服务静态备用路径/对比方案。
        边权重综合了链路 delay 和链路质量分数，权重越小越适合走。
        """
        if getattr(env, "_connectivity_mask", None) is None:
            env._refresh_topology_cache()

        graph = nx.Graph()
        graph.add_nodes_from(range(env.num_nodes))
        rows, cols = np.where(np.triu(env._connectivity_mask, k=1))
        for i, j in zip(rows.tolist(), cols.tolist()):
            link_quality = env._estimate_link_quality_deterministic(i, j)
            weight = float(link_quality.delay + 20.0 * (1.0 - link_quality.get_score()))
            graph.add_edge(i, j, weight=weight, delay=float(link_quality.delay), score=float(link_quality.get_score()))
        return graph

    def get_backup_paths(self,
                         env_or_graph,
                         primary_path: Sequence[int] | object,
                         k: int = 3,
                         source: Optional[int] = None,
                         destination: Optional[int] = None,
                         max_scan: int = 80,
                         avoid_primary_edges: bool = True) -> List[List[int]]:
        """基于 networkx.shortest_simple_paths 生成静态备用路径。

        这属于旧版/对比用路径生成方法：
            - 先基于当前拓扑快照建图；
            - 可选地删除主路径边，强迫备用路径绕开；
            - 按加权最短简单路径扫描候选；
            - 再用 is_valid_backup_path 过滤重叠过高的路径。

        你当前主线的局部动态 FRER 不依赖这个函数。
        """
        primary_nodes = self._path_nodes(primary_path)
        if source is None:
            source = primary_nodes[0] if primary_nodes else getattr(env_or_graph, "source", None)
        if destination is None:
            destination = primary_nodes[-1] if primary_nodes else getattr(env_or_graph, "destination", None)

        if source is None or destination is None:
            return []

        graph = env_or_graph if isinstance(env_or_graph, nx.Graph) else self.build_graph_from_env(env_or_graph)
        primary_tuple = tuple(primary_nodes)
        primary_edges = self._path_edges(primary_nodes)
        backups: List[List[int]] = []
        seen = {primary_tuple}

        candidate_graphs: List[nx.Graph] = []
        if avoid_primary_edges and primary_edges:
            # copy() 避免直接修改原图；remove_edges_from 删除主路径边来提高路径差异。
            edge_removed_graph = graph.copy()
            edge_removed_graph.remove_edges_from(list(primary_edges))
            candidate_graphs.append(edge_removed_graph)
        candidate_graphs.append(graph)

        for candidate_graph in candidate_graphs:
            scanned = 0
            try:
                for path in nx.shortest_simple_paths(candidate_graph, source, destination, weight="weight"):
                    scanned += 1
                    path_tuple = tuple(path)
                    if path_tuple in seen:
                        continue
                    if self.is_valid_backup_path(primary_nodes, path):
                        backups.append(list(path))
                        seen.add(path_tuple)
                    if len(backups) >= max(1, int(k)) or scanned >= max_scan:
                        break
            except (nx.NetworkXNoPath, nx.NodeNotFound, nx.NetworkXError):
                continue
            if len(backups) >= max(1, int(k)):
                break

        return backups

    def estimate_path_reliability(self, env, path: Sequence[int] | object) -> float:
        """估算单条路径可靠性。

        近似假设每一跳链路丢包相互独立，则整条路径可靠性为：
            ∏(1 - link_packet_loss)
        路径越长，乘积通常越小。
        """
        nodes = self._path_nodes(path)
        if len(nodes) < 2:
            return 0.0

        reliability = 1.0
        for u, v in zip(nodes[:-1], nodes[1:]):
            link_quality = env._estimate_link_quality_deterministic(u, v)
            reliability *= float(np.clip(1.0 - link_quality.packet_loss, 0.0, 1.0))
        return float(np.clip(reliability, 0.0, 1.0))

    @staticmethod
    def combine_reliabilities(reliabilities: Iterable[float]) -> float:
        """合并多副本可靠性。

        如果多条副本路径独立，至少一条成功的概率是：
            1 - ∏(1 - reliability_i)
        这就是 FRER 复制提升可靠性的基本数学模型。
        """
        fail_prob = 1.0
        for reliability in reliabilities:
            fail_prob *= (1.0 - float(np.clip(reliability, 0.0, 1.0)))
        return float(np.clip(1.0 - fail_prob, 0.0, 1.0))

    def rank_backup_paths(self,
                          env,
                          primary_path: Sequence[int] | object,
                          candidates: Iterable[object]) -> List[object]:
        """给候选备用路径排序。

        排序分数鼓励：
            - 可靠性高；
            - deadline 余量大；
            - 原本路径评分高；
        惩罚：
            - 边/节点重叠高；
            - 第一跳相同；
            - 跳数过多。
        """
        def backup_score(path: object) -> float:
            """内部打分函数。

            函数内部再定义函数是 Python 常见写法：
            backup_score 只在 rank_backup_paths 内使用，放在里面可以少暴露一个类方法。
            """
            metrics = self.overlap_metrics(primary_path, path)
            node_overlap = metrics["node_overlap"]
            edge_overlap = metrics["edge_overlap"]
            first_hop_overlap = metrics["same_first_hop"]
            last_hop_overlap = metrics["same_last_hop"]
            reliability = self.estimate_path_reliability(env, path)
            total_delay = self._path_attr(path, "total_delay", 0.0)
            hop_count = self._path_attr(path, "hop_count", max(len(self._path_nodes(path)) - 1, 0))
            deadline_margin = (env.deadline - total_delay) / max(env.deadline, 1e-6)
            return float(
                80.0 * reliability
                + 15.0 * np.clip(deadline_margin, -1.0, 1.0)
                + 0.15 * self._path_attr(path, "branch_score", 0.0)
                - 55.0 * edge_overlap
                - 30.0 * node_overlap
                - 200.0 * first_hop_overlap
                - 20.0 * last_hop_overlap
                - 1.5 * hop_count
            )

        backups = []
        for path in candidates:
            if self.is_valid_backup_path(primary_path, path):
                backups.append(path)
        backups.sort(key=backup_score, reverse=True)
        return backups

    def select_replica_paths(self,
                             env,
                             flow: Flow,
                             primary_path: object,
                             candidates: Iterable[object]) -> Tuple[List[object], List[float], str]:
        """选择最终用于复制的路径集合。

        返回：
            selected_paths: 第一个永远是主路径，后面是选中的备用路径；
            selected_reliabilities: 每条路径的可靠性估计；
            reason: 决策原因。

        该函数服务静态 FRER/对比方案；局部动态 FRER 的复制点和备用后续路径
        由 dynamic_frer_simulator.py 在传输过程中动态产生。
        """
        primary_reliability = self.estimate_path_reliability(env, primary_path)
        selected_paths: List[object] = [primary_path]
        selected_reliabilities: List[float] = [primary_reliability]
        reason = "primary_meets_target"

        if self.need_replication(flow, link_risk=1.0 - primary_reliability) or primary_reliability < flow.reliability_target:
            reason = "replicate_to_meet_reliability"
            backups = self.rank_backup_paths(env, primary_path, candidates)
            for backup in backups:
                if len(selected_paths) >= max(1, min(flow.max_replication_degree, self.max_replication_degree)):
                    break
                selected_paths.append(backup)
                selected_reliabilities.append(self.estimate_path_reliability(env, backup))
                if self.combine_reliabilities(selected_reliabilities) >= flow.reliability_target:
                    break

        return selected_paths, selected_reliabilities, reason
