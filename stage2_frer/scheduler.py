"""Slot scheduling for flows and path replicas.

本文件对应第二阶段里的“时隙调度 Scheduler”。

它做两件事：
    1. schedule_flows：按业务优先级给 Flow 分配超帧中的发送时隙，
       并计算 route_delay + queue_delay + slot_waiting_delay 是否满足 deadline；
    2. allocate_path_slots：给一条路径上的每一跳链路分配不冲突的时隙，
       用于估算复制副本在链路资源上的占用。

这里是轻量级调度模型，不是完整 MAC 层仿真；它的目标是把“路由选择”和
“时隙等待/资源占用”关联起来，便于论文指标统计。
"""

from __future__ import annotations
from dataclasses import dataclass
from math import ceil
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from common.flow import Flow


@dataclass
class ScheduledFlowResult:
    """单条业务流的调度结果。

    feasible=True 表示总时延没有超过 flow.deadline。
    total_delay = route_delay + queue_delay + slot_waiting_delay。
    """

    flow: Flow
    assigned_slot: int
    frame_index: int
    priority_score: float
    route_delay: float
    queue_delay: float
    slot_waiting_delay: float
    total_delay: float
    feasible: bool
    reason: str = "scheduled"


@dataclass
class SlotAllocation:
    """一条副本路径的逐链路时隙分配结果。

    slots 中的每个元素是 (u, v, start_slot)，表示链路 u-v 从 start_slot 开始占用。
    path_index 用来区分主副本、备用副本等不同复制路径。
    """

    path_index: int
    path_nodes: List[int]
    slots: List[Tuple[int, int, int]]
    slot_count: int
    feasible: bool
    finish_time_ms: float
    reason: str


class SlotScheduler:
    """时隙调度器。

    num_slots 表示一个超帧里有多少个时隙，例如 10 就是 |1|2|...|10|。
    slot_duration_ms 表示每个时隙持续多久。
    slot_capacity_bits 表示一个时隙最多能承载多少 bit，用于估算大包需要几个时隙。
    guard_slots 是保护间隔，避免相邻传输过近造成冲突。
    """

    NUM_SLOTS = 10

    def __init__(self,
                 num_slots: int = NUM_SLOTS,
                 slot_duration_ms: float = 1.0,
                 slot_capacity_bits: int = 12000,
                 guard_slots: int = 0):
        self.num_slots = max(1, int(num_slots))
        self.slot_duration_ms = float(slot_duration_ms)
        self.slot_capacity_bits = max(1, int(slot_capacity_bits))
        self.guard_slots = max(0, int(guard_slots))

    @staticmethod
    def _path_nodes(path: Sequence[int] | object) -> List[int]:
        """统一把 path 转成节点列表。

        有些路径对象是普通 list，如 [0, 5, 9]；
        有些路径对象是 PathBranch，节点存在 path.path_nodes 里。
        hasattr(path, "path_nodes") 用来判断对象是否有这个属性。
        """
        if hasattr(path, "path_nodes"):
            return list(getattr(path, "path_nodes"))
        return list(path)  # type: ignore[arg-type]

    @staticmethod
    def _link_key(u: int, v: int) -> Tuple[int, int]:
        """把无向链路规范化。

        (1, 5) 和 (5, 1) 在无线链路里表示同一条链路，
        所以统一保存成较小节点在前的 tuple，方便查冲突。
        """
        return (u, v) if u <= v else (v, u)

    def schedule_flows(self,
                       flows: Iterable[Flow],
                       route_delays: Optional[Dict[int, float]] = None,
                       queue_delays: Optional[Dict[int, float]] = None) -> Tuple[List[ScheduledFlowResult], Dict[str, float]]:
        """按优先级给多条 Flow 分配发送时隙。

        Iterable[Flow] 表示参数可以是 list、tuple 或其他可迭代对象。
        Optional[Dict[int, float]] 表示可以传字典，也可以传 None。

        排序规则：
            priority_score 高的先排；
            priority 高的先排；
            deadline 小的先排。
        """
        route_delays = route_delays or {}
        queue_delays = queue_delays or {}
        # sorted(..., reverse=True) 表示按 key 从大到小排序。
        # key 返回一个元组时，Python 会先比第 1 项，相同再比第 2 项。
        ordered = sorted(
            list(flows),
            key=lambda flow: (flow.priority_score, flow.priority, -float(flow.deadline)),
            reverse=True,
        )

        results: List[ScheduledFlowResult] = []
        for rank, flow in enumerate(ordered):
            # divmod(rank, self.num_slots) 同时得到商和余数：
            # rank=13, num_slots=10 -> frame_index=1, slot_offset=3。
            frame_index, slot_offset = divmod(rank, self.num_slots)
            assigned_slot = slot_offset + 1
            waiting_slots = frame_index * self.num_slots + slot_offset
            slot_waiting_delay = waiting_slots * self.slot_duration_ms
            route_delay = float(route_delays.get(flow.flow_id, 0.0))
            queue_delay = float(queue_delays.get(flow.flow_id, 0.0))
            total_delay = route_delay + queue_delay + slot_waiting_delay
            feasible = total_delay <= float(flow.deadline)

            results.append(ScheduledFlowResult(
                flow=flow,
                assigned_slot=assigned_slot,
                frame_index=frame_index,
                priority_score=flow.priority_score,
                route_delay=route_delay,
                queue_delay=queue_delay,
                slot_waiting_delay=slot_waiting_delay,
                total_delay=total_delay,
                feasible=feasible,
                reason="scheduled" if feasible else "deadline_miss",
            ))

        used_slots = len(results)
        frames_used = max((item.frame_index for item in results), default=-1) + 1
        capacity = max(frames_used * self.num_slots, 1)
        metrics = {
            # 资源利用率：实际用了多少业务时隙 / 当前开启的超帧总容量。
            "resource_utilization": used_slots / capacity,
            "deadline_satisfaction_ratio": sum(int(item.feasible) for item in results) / max(len(results), 1),
            "avg_waiting_delay": float(np.mean([item.slot_waiting_delay for item in results])) if results else 0.0,
            "max_waiting_delay": float(np.max([item.slot_waiting_delay for item in results])) if results else 0.0,
            "num_slots": float(self.num_slots),
            "slot_duration_ms": float(self.slot_duration_ms),
        }
        return results, metrics

    def allocate_path_slots(self,
                            paths: Iterable[Sequence[int] | object],
                            flow: Flow,
                            existing_schedule: Optional[Dict[Tuple[int, int], set]] = None
                            ) -> Tuple[List[SlotAllocation], Dict[Tuple[int, int], set]]:
        """给主/备复制路径分配链路时隙。

        这个函数更偏“路径副本资源占用”：
            paths 里可以放主路径和备用路径；
            每条路径的每一跳都要占用链路上的若干时隙；
            同一条链路不能在相同时隙被重复占用。

        返回值是 (allocations, schedule)：
            allocations: 每条路径的分配结果；
            schedule: 链路 -> 已占用时隙集合，可传给下一次调度继续累积。

        例子：
            paths = [[0, 3, 8], [0, 5, 8]]
            表示主路径 0->3->8 和备用路径 0->5->8。
            如果每个包只占 1 个时隙，则可能得到：
                主路径: 0->3 用 slot0，3->8 用 slot1
                备用路径: 0->5 用 slot0，5->8 用 slot1
            不同链路可以复用同一 slot；同一链路不允许复用同一 slot。
        """
        # ceil 向上取整：如果一个包略大于一个时隙容量，就需要 2 个时隙。
        # 例如 packet_size=18000bit，slot_capacity_bits=12000bit，则 packet_slots=2。
        # max(..., 1) 保证即使参数异常，也至少占用 1 个时隙。
        packet_slots = max(1, int(ceil(flow.packet_size / max(self.slot_capacity_bits, 1))))

        # schedule 是全局链路占用表：
        #   key   = (u, v)，表示一条无向链路；
        #   value = {0, 2, 3}，表示这条链路已经被占用的时隙集合。
        schedule: Dict[Tuple[int, int], set] = {}
        if existing_schedule:
            # set(slots) 做一次拷贝，避免直接修改调用者传进来的原始 schedule。
            # 这样本函数内部 update 时，不会意外污染外部已有调度表。
            schedule = {link: set(slots) for link, slots in existing_schedule.items()}

        # allocations 保存每条路径最终分配到的时隙结果。
        allocations: List[SlotAllocation] = []

        # enumerate(paths) 同时给出路径编号 path_index 和路径内容 path。
        # path_index=0 通常可以理解为主路径，path_index=1 通常是第一条备用路径。
        for path_index, path in enumerate(paths):
            path_nodes = self._path_nodes(path)

            # allocated_slots 记录当前这一条路径上每一跳的分配结果。
            # 每个元素是 (u, v, found_start)，表示链路 u->v 从 found_start slot 开始发送。
            allocated_slots: List[Tuple[int, int, int]] = []

            # earliest_slot 表示当前路径下一跳最早能从哪个时隙开始。
            # 它保证同一条路径上的转发顺序是前一跳完成后，后一跳才能发送。
            earliest_slot = 0
            feasible = True
            reason = "scheduled"

            # zip(path_nodes[:-1], path_nodes[1:]) 会把节点路径转成逐跳链路。
            # 例如 [0, 3, 8] -> (0, 3), (3, 8)。
            for u, v in zip(path_nodes[:-1], path_nodes[1:]):
                link = self._link_key(u, v)

                # setdefault 的含义：
                #   如果 schedule 里已有 link，就返回已有集合；
                #   如果没有，就新建一个空 set，并放入 schedule。
                used_slots = schedule.setdefault(link, set())
                found_start = None

                # latest_start 是本链路最晚可以开始的位置。
                # 如果 num_slots=10 且 packet_slots=2，最晚从 slot8 开始，占用 slot8、slot9。
                latest_start = max(self.num_slots - packet_slots, -1)

                # 从 earliest_slot 开始试探，寻找第一段不冲突的连续时隙。
                for start_slot in range(earliest_slot, latest_start + 1):
                    # candidate_slots 是本次真正占用的时隙；
                    # guard_before/guard_after 是保护间隔。
                    # 例如 packet_slots=2, start_slot=3，则 candidate_slots={3,4}。
                    candidate_slots = set(range(start_slot, start_slot + packet_slots))

                    # guard_slots 表示保护时隙，避免相邻传输太贴近。
                    # 例如 guard_slots=1，则 start_slot 前后各留 1 个保护位置。
                    guard_before = set(range(max(0, start_slot - self.guard_slots), start_slot))
                    guard_after = set(range(
                        start_slot + packet_slots,
                        min(self.num_slots, start_slot + packet_slots + self.guard_slots),
                    ))
                    # | 是集合并集，& 是集合交集。
                    # 如果候选占用集合和 used_slots 没有交集，就说明这段时隙可用。
                    # 这里检查的是：真正发送时隙 + 保护时隙，是否和已有占用冲突。
                    if not ((candidate_slots | guard_before | guard_after) & used_slots):
                        found_start = start_slot
                        break

                if found_start is None:
                    # 找不到可用时隙，说明这条路径无法完整调度。
                    # 注意这里 break 只退出当前路径的逐跳分配，后面的其他路径仍会继续尝试。
                    feasible = False
                    reason = "insufficient_slots"
                    break

                # 真正写入 schedule 的是发送占用时隙 reserved。
                # 当前模型在冲突检查时考虑 guard slots，但没有把 guard slots 也写入占用表；
                # 如果后面要做更严格 MAC 调度，可以把 guard_before/guard_after 也一起 update。
                reserved = set(range(found_start, found_start + packet_slots))
                # update 会把 reserved 里的所有时隙加入 used_slots。
                used_slots.update(reserved)

                # 记录当前链路从哪个 slot 开始发送。
                allocated_slots.append((u, v, found_start))

                # 下一跳必须等当前跳发送完成并跨过保护间隔后才能开始。
                earliest_slot = found_start + packet_slots + self.guard_slots

            # finish_time_ms 是当前路径最后一个已分配时隙结束后的时间估计。
            # 如果路径中途 infeasible，这里表示失败前已经安排到的最晚位置。
            finish_time_ms = earliest_slot * self.slot_duration_ms

            # 把当前路径的调度结果打包成 SlotAllocation，供 FRER 决策/仿真统计使用。
            allocations.append(SlotAllocation(
                path_index=path_index,
                path_nodes=path_nodes,
                slots=allocated_slots,
                slot_count=len(allocated_slots) * packet_slots,
                feasible=feasible,
                finish_time_ms=float(finish_time_ms),
                reason=reason,
            ))

        return allocations, schedule
