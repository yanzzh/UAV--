"""Packet-level FRER simulation utilities.

这个文件负责“包级 FRER 仿真”。

路由环境可以估算每条链路的 delay 和 packet_loss；本文件把这些估计转成
可观察的包副本事件：

    复制产生多个副本
        -> 每个副本沿自己的路径逐跳传输
        -> 每一跳根据 packet_loss 判断是否丢包
        -> 到达目的端的第一个副本 ACCEPT
        -> 后续同 packet_id 的副本 DROP_DUPLICATE

它主要服务旧版静态 FRER 和 demo 可视化。当前局部动态 FRER 也会复用
PacketCopyEvent / FRERSimulationResult 这些数据结构来统一输出结果。
"""

from __future__ import annotations
from dataclasses import dataclass, field
from random import Random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from stage2_frer.frer_manager import FRERManager


@dataclass
class PacketCopyEvent:
    """一个包副本的完整传输事件。

    如果一个 packet 被复制成两份，则通常会有两个 PacketCopyEvent：
        Copy1: Primary
        Copy2: Backup1

    hop_trace 会记录每一跳是否连通、距离、时延、丢包率和随机采样值，
    因此非常适合写 trace JSON 或排查“为什么这个副本丢了”。
    """

    copy_name: str
    packet_id: str
    path_role: str
    path_nodes: List[int]
    route_delay_ms: float
    slot_finish_ms: float
    arrival_time_ms: Optional[float]
    slots: List[Tuple[int, int, int]]
    allocation_feasible: bool
    delivered: bool
    lost: bool
    lost_hop: Optional[Tuple[int, int]] = None
    loss_probability: float = 0.0
    destination_action: str = "NOT_ARRIVED"
    hop_trace: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """转换成普通 dict，方便 json.dump 保存。

        dataclass 对象不能总是直接被 JSON 序列化，所以这里显式列出字段。
        Dict[str, object] 表示字典 key 是字符串，value 可以是任意对象。
        """
        return {
            "copy": self.copy_name,
            "packet_id": self.packet_id,
            "path_role": self.path_role,
            "path_nodes": self.path_nodes,
            "route_delay_ms": self.route_delay_ms,
            "slot_finish_ms": self.slot_finish_ms,
            "arrival_time_ms": self.arrival_time_ms,
            "slots": self.slots,
            "allocation_feasible": self.allocation_feasible,
            "delivered": self.delivered,
            "lost": self.lost,
            "lost_hop": self.lost_hop,
            "loss_probability": self.loss_probability,
            "destination_action": self.destination_action,
            "hop_trace": self.hop_trace,
        }


@dataclass
class FRERSimulationResult:
    """一次 FRER 包传输仿真的汇总结果。

    events 保存所有副本的传输事件；
    delivered 表示是否至少有一个副本被目的端接受；
    duplicate_packets 表示被目的端消除的重复副本数量；
    first_arrival_time_ms 是第一个成功到达副本的到达时间。
    """

    packet_id: str
    events: List[PacketCopyEvent]
    delivered: bool
    accepted_packets: int
    duplicate_packets: int
    lost_copies: int
    transmitted_copies: int
    redundant_copy_budget: int
    first_arrival_time_ms: Optional[float]

    @property
    def packet_delivery_ratio(self) -> float:
        """包投递率。单包仿真里成功就是 1，失败就是 0。"""
        return 1.0 if self.delivered else 0.0

    @property
    def duplicate_elimination_rate(self) -> float:
        """重复包消除率。

        redundant_copy_budget = transmitted_copies - 1，表示理论上最多会出现多少冗余副本。
        """
        return self.duplicate_packets / max(self.redundant_copy_budget, 1)

    @property
    def copy_loss_rate(self) -> float:
        """副本丢失率：丢失副本数 / 发送副本数。"""
        return self.lost_copies / max(self.transmitted_copies, 1)

    @property
    def copy_failure_rate(self) -> float:
        """兼容指标名，当前等价于 copy_loss_rate。"""
        return self.copy_loss_rate

    def event_dicts(self) -> List[Dict[str, object]]:
        """把所有副本事件转换成 dict 列表，便于保存或画图。"""
        return [event.to_dict() for event in self.events]


class FRERPacketSimulator:
    """包级 FRER 仿真器。

    seed 控制随机丢包采样。相同 seed 下随机结果可复现；
    seed 不同则可以批量统计不同随机丢包情况下的成功率。
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = Random(seed)

    @staticmethod
    def _path_nodes(path: Sequence[int] | object) -> List[int]:
        """统一读取路径节点列表，兼容 list 和带 path_nodes 属性的对象。"""
        if hasattr(path, "path_nodes"):
            return list(getattr(path, "path_nodes"))
        return list(path)  # type: ignore[arg-type]

    @staticmethod
    def _path_delay(path: Sequence[int] | object) -> float:
        """读取路径对象已有的 total_delay；普通 list 没有该属性则返回 0。"""
        if hasattr(path, "total_delay"):
            return float(getattr(path, "total_delay"))
        return 0.0

    def _simulate_copy(self,
                       env,
                       packet_id: str,
                       copy_index: int,
                       path,
                       allocation,
                       enable_random_loss: bool = True) -> PacketCopyEvent:
        """模拟单个副本沿一条路径传输。

        enable_random_loss=True 时，每一跳都会抽一个 [0,1) 随机数 sample：
            sample < hop_loss  -> 这一跳丢包
            sample >= hop_loss -> 这一跳通过

        如果链路本身不连通，则 hop_loss 直接视为 1.0，副本必丢。
        """
        nodes = self._path_nodes(path)
        path_role = "Primary" if copy_index == 1 else f"Backup{copy_index - 1}"
        allocation_feasible = bool(getattr(allocation, "feasible", False))
        slots = list(getattr(allocation, "slots", []))
        slot_finish_ms = float(getattr(allocation, "finish_time_ms", 0.0))

        route_delay_ms = 0.0
        hop_trace: List[Dict[str, object]] = []
        lost_hop = None
        loss_probability = 0.0

        if not allocation_feasible:
            # 时隙分配失败时，认为副本没有成功发送出去。
            return PacketCopyEvent(
                copy_name=f"Copy{copy_index}",
                packet_id=packet_id,
                path_role=path_role,
                path_nodes=nodes,
                route_delay_ms=0.0,
                slot_finish_ms=slot_finish_ms,
                arrival_time_ms=None,
                slots=slots,
                allocation_feasible=False,
                delivered=False,
                lost=True,
                lost_hop=None,
                loss_probability=1.0,
                destination_action="NOT_SENT_INFEASIBLE_SLOTS",
                hop_trace=[],
            )

        # zip(nodes[:-1], nodes[1:]) 会生成相邻节点对：
        # [0, 3, 5] -> (0,3), (3,5)，正好对应路径上的每一跳。
        for u, v in zip(nodes[:-1], nodes[1:]):
            if getattr(env, "_connectivity_mask", None) is None:
                env._refresh_topology_cache()
            connected = bool(env._connectivity_mask[int(u), int(v)])
            distance = float(np.linalg.norm(env.node_positions[int(u)] - env.node_positions[int(v)]))
            if connected:
                # 使用环境的确定性链路质量估计，保证同一拓扑下链路参数一致。
                link_quality = env._estimate_link_quality_deterministic(u, v)
                hop_loss = float(np.clip(link_quality.packet_loss, 0.0, 1.0))
                hop_delay = float(link_quality.delay)
            else:
                hop_loss = 1.0
                hop_delay = 0.0
            route_delay_ms += hop_delay

            sample = self.rng.random()
            hop_lost = (not connected) or bool(enable_random_loss and sample < hop_loss)
            hop_trace.append({
                "from": int(u),
                "to": int(v),
                "connected": connected,
                "distance_m": distance,
                "delay_ms": hop_delay,
                "packet_loss": hop_loss,
                "random_sample": sample,
                "delivered": not hop_lost,
            })
            if hop_lost:
                lost_hop = (int(u), int(v))
                loss_probability = hop_loss
                break

        lost = lost_hop is not None
        # 到达时间 = 路径传播/链路时延 + 时隙调度完成时间。
        arrival_time = None if lost else route_delay_ms + slot_finish_ms
        return PacketCopyEvent(
            copy_name=f"Copy{copy_index}",
            packet_id=packet_id,
            path_role=path_role,
            path_nodes=nodes,
            route_delay_ms=route_delay_ms,
            slot_finish_ms=slot_finish_ms,
            arrival_time_ms=arrival_time,
            slots=slots,
            allocation_feasible=True,
            delivered=not lost,
            lost=lost,
            lost_hop=lost_hop,
            loss_probability=loss_probability,
            destination_action="NOT_ARRIVED" if lost else "PENDING_ELIMINATION",
            hop_trace=hop_trace,
        )

    def simulate_decision(self,
                          env,
                          decision,
                          packet_id: Optional[str] = None,
                          enable_random_loss: bool = True) -> FRERSimulationResult:
        """模拟一次 FRERDecision 对应的所有副本传输。

        decision.selected_paths 里保存主路径和被选中的备用路径；
        decision.allocations 里保存每条路径对应的时隙分配。

        目的端消重流程：
            1. 先筛出成功到达的副本；
            2. 按 arrival_time_ms 从早到晚排序；
            3. 第一个 packet_id 被 accept；
            4. 后续相同 packet_id 被 drop duplicate。
        """
        packet_id = packet_id or f"flow-{decision.flow.flow_id}-packet-1"
        selected_paths = list(getattr(decision, "selected_paths", []))
        allocations = list(getattr(decision, "allocations", []))

        events: List[PacketCopyEvent] = []
        for copy_index, path in enumerate(selected_paths, start=1):
            allocation = allocations[copy_index - 1] if copy_index - 1 < len(allocations) else None
            events.append(self._simulate_copy(
                env=env,
                packet_id=packet_id,
                copy_index=copy_index,
                path=path,
                allocation=allocation,
                enable_random_loss=enable_random_loss,
            ))

        # 列表推导式：[x for x in xs if 条件]，这里筛出真正到达目的端的副本。
        delivered_events = [event for event in events if event.delivered and event.arrival_time_ms is not None]
        delivered_events.sort(key=lambda item: float(item.arrival_time_ms))

        frer_manager = FRERManager()
        accepted_packets = 0
        duplicate_packets = 0
        for event in delivered_events:
            if frer_manager.accept_packet(packet_id):
                event.destination_action = "ACCEPT"
                accepted_packets += 1
            else:
                event.destination_action = "DROP_DUPLICATE"
                duplicate_packets += 1

        # 丢失副本 arrival_time_ms=None，排序时放到最后，方便画图/打印。
        events.sort(key=lambda item: float("inf") if item.arrival_time_ms is None else float(item.arrival_time_ms))
        transmitted_copies = len(events)
        lost_copies = sum(int(event.lost) for event in events)
        first_arrival = delivered_events[0].arrival_time_ms if delivered_events else None
        return FRERSimulationResult(
            packet_id=packet_id,
            events=events,
            delivered=accepted_packets > 0,
            accepted_packets=accepted_packets,
            duplicate_packets=duplicate_packets,
            lost_copies=lost_copies,
            transmitted_copies=transmitted_copies,
            redundant_copy_budget=max(transmitted_copies - 1, 0),
            first_arrival_time_ms=first_arrival,
        )
