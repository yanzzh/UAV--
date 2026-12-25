"""Dynamic online FRER simulation.

本文件是你当前第二阶段主线的核心：局部动态 FRER。

核心思想：
    1. 不提前固定完整主路径/备用路径；
    2. 数据包沿第一阶段训练好的 TS-GNN 模型逐跳前进；
    3. 每一跳根据链路丢包率、时延、队列、邻居稀疏度、deadline 压力计算风险；
    4. 当风险超过阈值时，在当前节点触发复制；
    5. 主副本继续沿原本下一跳走，备用副本从复制点开始动态寻找另一条后续路径；
    6. 目的端根据 packet_id 接收首达副本并消除重复副本。

demo_frer_packet_process.py 和 evaluate_dynamic_frer.py 都应该调用这里的函数，
避免每个脚本自己写一套 FRER 逻辑导致结果不一致。
"""

from random import Random
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from common.flow import Flow
from stage2_frer.frer_manager import FRERManager
from stage2_frer.frer_packet_simulator import FRERSimulationResult, PacketCopyEvent
from stage1_routing.ts_gnn_router import TSGNNRouterAgent


def edge_key(u: int, v: int) -> Tuple[int, int]:
    """把无向边规范化为 tuple。

    无线链路通常不区分 (u, v) 和 (v, u)，所以统一成小编号在前。
    Tuple[int, int] 是类型注解，表示返回两个整数组成的元组。
    """
    return (int(u), int(v)) if int(u) <= int(v) else (int(v), int(u))


def select_dynamic_action(env: EnhancedRoutingEnv,
                          agent: TSGNNRouterAgent,
                          visited_nodes: set,
                          avoid_edges: set,
                          avoid_nodes: set,
                          avoid_first_hop: Optional[Tuple[int, int]],
                          hop_index: int,
                          destination: int,
                          loop_policy: str = "soft",
                          recent_blocked_nodes: Optional[set] = None) -> Optional[Tuple[int, int, object, Dict[str, object]]]:
    """用训练好的 TS-GNN 模型动态选择下一跳。

    这是“第一阶段模型如何服务第二阶段”的关键函数：
        env.prepare_decision_observation() 生成当前局部图观测；
        agent.predict_q_values(obs) 输出候选邻居 Q 值；
        再结合备用路径约束/环路策略/链路可靠性对 Q 值做修正；
        最后返回得分最高的动作。

    返回 Optional[...]：
        如果没有可选邻居，返回 None；
        否则返回 (action, next_node, link_quality, action_info)。
    """
    obs = env.prepare_decision_observation()
    q_values = agent.predict_q_values(obs)
    valid_actions = np.where(obs["candidate_mask"] > 0)[0].tolist()
    neighbors = list(getattr(env, "_cached_action_neighbors", []) or [])
    valid_actions = [a for a in valid_actions if a < len(neighbors)]
    if not valid_actions:
        return None

    current = int(env.current_node)
    destination = int(destination)
    loop_policy = str(loop_policy).lower()
    recent_blocked_nodes = recent_blocked_nodes or set()
    reliability_aware_backup = bool(avoid_edges or avoid_nodes or avoid_first_hop is not None)
    current_distance = float(np.linalg.norm(env.node_positions[current] - env.node_positions[destination]))
    scored = []
    for action in valid_actions:
        next_node, link_quality = neighbors[action]
        next_node = int(next_node)
        # recent_blocked_nodes 用于避免刚走到一个节点又立刻回头，减少局部来回震荡。
        if next_node in recent_blocked_nodes and next_node != destination:
            continue
        # hard 模式直接禁止访问已访问节点；soft 模式允许但给较大惩罚。
        if loop_policy == "hard" and next_node in visited_nodes and next_node != destination:
            continue

        raw_q = float(q_values[action])
        q = raw_q
        penalties = []
        bonuses = []
        edge = edge_key(current, next_node)

        if reliability_aware_backup:
            # 备用副本选路时，仅靠模型 Q 值可能会贴着主路径走。
            # 因此这里额外加入可靠性、链路质量、朝目的节点推进程度等启发式项。
            packet_loss = float(np.clip(getattr(link_quality, "packet_loss", 1.0), 0.0, 1.0))
            reliability = 1.0 - packet_loss
            link_score_fn = getattr(link_quality, "get_score", None)
            link_score = float(link_score_fn()) if callable(link_score_fn) else reliability
            link_score = float(np.clip(link_score, 0.0, 1.0))
            delay = float(max(getattr(link_quality, "delay", 0.0), 0.0))
            delay_ratio = float(np.clip(delay / max(float(getattr(env, "deadline", 1.0)), 1e-6), 0.0, 2.0))
            bandwidth = float(max(getattr(link_quality, "bandwidth", 0.0), 0.0))
            bandwidth_norm = float(np.clip(bandwidth / 10.0, 0.0, 1.0))
            next_distance = float(np.linalg.norm(env.node_positions[next_node] - env.node_positions[destination]))
            progress = float(np.clip((current_distance - next_distance) / max(float(env.comm_range), 1e-6), -1.0, 1.0))

            q += 40.0 * reliability
            q += 14.0 * link_score
            q += 18.0 * progress
            q += 6.0 * bandwidth_norm
            q -= 35.0 * packet_loss
            q -= 10.0 * delay_ratio
            bonuses.extend([
                f"reliability={reliability:.3f}",
                f"link_score={link_score:.3f}",
                f"progress={progress:.3f}",
            ])

        if hop_index == 0 and avoid_first_hop is not None and edge == avoid_first_hop:
            q -= 18.0 if reliability_aware_backup else 1_000_000.0
            penalties.append("avoid_same_first_hop")
        if edge in avoid_edges:
            q -= 12.0 if reliability_aware_backup else 1_000_000.0
            penalties.append("avoid_primary_edge")
        if next_node in avoid_nodes and next_node != destination:
            q -= 6.0 if reliability_aware_backup else 35.0
            penalties.append("avoid_primary_node")
        if loop_policy == "soft" and next_node in visited_nodes and next_node != destination:
            q -= 80.0
            penalties.append("soft_visited_penalty")

        # scored 保存所有候选动作的最终分数和解释项，后面按 q 从大到小排序。
        scored.append((q, action, next_node, link_quality, penalties, edge, bonuses))
    if not scored:
        return None

    candidate_pool = scored
    candidate_pool.sort(key=lambda item: item[0], reverse=True)
    best_q, action, next_node, link_quality, penalties, _, bonuses = candidate_pool[0]
    return action, next_node, link_quality, {
        "q_value": best_q,
        "raw_q_value": float(q_values[action]),
        "diversity_penalties": penalties,
        "backup_score_terms": bonuses,
    }


def simulate_dynamic_copy(env: EnhancedRoutingEnv,
                          agent: TSGNNRouterAgent,
                          flow: Flow,
                          copy_index: int,
                          packet_id: str,
                          rng: Random,
                          enable_random_loss: bool,
                          avoid_edges: Optional[set] = None,
                          avoid_nodes: Optional[set] = None,
                          avoid_first_hop: Optional[Tuple[int, int]] = None,
                          forced_first_action: Optional[int] = None,
                          initial_visited_nodes: Optional[set] = None,
                          loop_policy: str = "soft",
                          max_steps: Optional[int] = None) -> PacketCopyEvent:
    """模拟一个副本从当前 env.current_node 开始动态传输。

    这个函数既可以模拟主副本，也可以模拟备用副本：
        copy_index=1 -> Primary；
        copy_index=2 -> Backup1。

    重要参数：
        avoid_edges/avoid_nodes/avoid_first_hop:
            备用副本用来避开主副本后续路径，提高路径多样性；
        forced_first_action:
            局部复制触发后，主副本第一跳应该继续走触发前已经选中的动作；
        initial_visited_nodes:
            从复制点继续走时，前缀路径上的节点也算访问过，减少环路；
        loop_policy:
            soft 表示允许回到旧节点但强惩罚，hard 表示直接禁止。
    """
    avoid_edges = avoid_edges or set()
    avoid_nodes = avoid_nodes or set()
    loop_policy = str(loop_policy).lower()
    max_steps = int(max_steps or env.max_steps)

    path_role = "Primary" if copy_index == 1 else f"Backup{copy_index - 1}"
    path_nodes = [int(env.current_node)]
    visited_nodes = set(initial_visited_nodes or set())
    visited_nodes.add(int(env.current_node))
    hop_trace: List[Dict[str, object]] = []
    slots: List[Tuple[int, int, int]] = []
    route_delay_ms = 0.0
    lost_hop = None
    loss_probability = 0.0
    destination_action = "NOT_ARRIVED"

    for hop_index in range(max_steps):
        current = int(env.current_node)
        if current == int(flow.destination):
            break

        selected = None
        if hop_index == 0 and forced_first_action is not None:
            # 局部 FRER 中，触发复制时已经知道主副本原本要走哪一跳；
            # forced_first_action 保证主副本继续执行原计划，备用副本再另选路径。
            obs = env.prepare_decision_observation()
            q_values = agent.predict_q_values(obs)
            neighbors = list(getattr(env, "_cached_action_neighbors", []) or [])
            action = int(forced_first_action)
            if 0 <= action < len(neighbors) and obs["candidate_mask"][action] > 0:
                next_node, link_quality = neighbors[action]
                next_node = int(next_node)
                previous_node = path_nodes[-2] if len(path_nodes) >= 2 else None
                allowed_by_loop = (
                    next_node == int(flow.destination)
                    or (
                        next_node != previous_node
                        and (loop_policy != "hard" or next_node not in visited_nodes)
                    )
                )
                if allowed_by_loop:
                    selected = (
                        action,
                        next_node,
                        link_quality,
                        {
                            "q_value": float(q_values[action]),
                            "raw_q_value": float(q_values[action]),
                            "diversity_penalties": ["forced_primary_first_hop"],
                        },
                    )

        if selected is None:
            # 没有强制第一跳时，完全交给模型和动态约束选择下一跳。
            selected = select_dynamic_action(
                env=env,
                agent=agent,
                visited_nodes=visited_nodes,
                avoid_edges=avoid_edges,
                avoid_nodes=avoid_nodes,
                avoid_first_hop=avoid_first_hop,
                hop_index=hop_index,
                destination=int(flow.destination),
                loop_policy=loop_policy,
                recent_blocked_nodes={path_nodes[-2]} if len(path_nodes) >= 2 else set(),
            )
        if selected is None:
            # 无邻居/无合法动作，副本无法继续传输。
            destination_action = "NO_NEIGHBOR"
            break

        action, next_node, link_quality, action_info = selected
        if getattr(env, "_connectivity_mask", None) is None:
            env._refresh_topology_cache()
        connected = bool(env._connectivity_mask[current, next_node])
        from_pos = env.node_positions[current].copy()
        to_pos = env.node_positions[next_node].copy()
        distance = float(np.linalg.norm(from_pos - to_pos))

        if connected:
            hop_loss = float(np.clip(link_quality.packet_loss, 0.0, 1.0))
            hop_delay = float(link_quality.delay)
        else:
            hop_loss = 1.0
            hop_delay = 0.0

        # 随机丢包：enable_random_loss=False 时，只要链路连通就不会按概率丢。
        sample = rng.random()
        hop_lost = (not connected) or bool(enable_random_loss and sample < hop_loss)
        route_delay_ms += hop_delay
        slots.append((current, next_node, hop_index))
        path_nodes.append(next_node)
        hop_trace.append({
            "step": hop_index,
            "from": current,
            "to": next_node,
            "from_pos": [float(from_pos[0]), float(from_pos[1])],
            "to_pos": [float(to_pos[0]), float(to_pos[1])],
            "connected": connected,
            "distance_m": distance,
            "delay_ms": hop_delay,
            "packet_loss": hop_loss,
            "random_sample": sample,
            "delivered": not hop_lost,
            **action_info,
        })

        if hop_lost:
            lost_hop = (current, next_node)
            loss_probability = hop_loss
            break

        # 真正推进环境到下一节点。路径不是一次算完，而是每一步动态 step。
        _, _, done, info = env.step(int(action), return_state=False)
        visited_nodes.add(next_node)
        if done:
            if int(env.current_node) == int(flow.destination):
                destination_action = "PENDING_ELIMINATION"
            else:
                destination_action = str(info.get("reason", "STOPPED")).upper()
            break
    else:
        # for 循环正常跑满 max_steps 且没有 break，会进入 else，表示超步数失败。
        destination_action = "MAX_STEPS"

    delivered = (lost_hop is None and path_nodes[-1] == int(flow.destination))
    slot_finish_ms = float(len(slots))
    arrival_time = route_delay_ms + slot_finish_ms if delivered else None
    if delivered:
        destination_action = "PENDING_ELIMINATION"

    return PacketCopyEvent(
        copy_name=f"Copy{copy_index}",
        packet_id=packet_id,
        path_role=path_role,
        path_nodes=path_nodes,
        route_delay_ms=float(route_delay_ms),
        slot_finish_ms=slot_finish_ms,
        arrival_time_ms=arrival_time,
        slots=slots,
        allocation_feasible=True,
        delivered=delivered,
        lost=not delivered,
        lost_hop=lost_hop,
        loss_probability=loss_probability,
        destination_action=destination_action,
        hop_trace=hop_trace,
    )


def finalize_frer_simulation(packet_id: str, events: List[PacketCopyEvent]) -> FRERSimulationResult:
    """汇总多个副本事件，并执行目的端重复包消除。

    规则：
        - 所有 delivered=True 且有 arrival_time_ms 的副本按到达时间排序；
        - 第一个到达的 packet_id 被 ACCEPT；
        - 之后相同 packet_id 的副本被 DROP_DUPLICATE；
        - 如果没有任何副本到达，则 delivered=False。
    """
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

    events.sort(key=lambda item: float("inf") if item.arrival_time_ms is None else float(item.arrival_time_ms))
    first_arrival = delivered_events[0].arrival_time_ms if delivered_events else None
    lost_copies = sum(int(event.lost) for event in events)
    return FRERSimulationResult(
        packet_id=packet_id,
        events=events,
        delivered=accepted_packets > 0,
        accepted_packets=accepted_packets,
        duplicate_packets=duplicate_packets,
        lost_copies=lost_copies,
        transmitted_copies=len(events),
        redundant_copy_budget=max(len(events) - 1, 0),
        first_arrival_time_ms=first_arrival,
    )


def event_reliability(event: PacketCopyEvent) -> float:
    """根据 hop_trace 估计该副本路径可靠性。

    近似假设各跳独立，路径可靠性为每一跳 (1 - packet_loss) 的乘积。
    """
    reliability = 1.0
    for hop in event.hop_trace:
        reliability *= 1.0 - float(hop.get("packet_loss", 1.0))
    return float(np.clip(reliability, 0.0, 1.0))


def build_dynamic_decision(flow: Flow, simulation: FRERSimulationResult) -> SimpleNamespace:
    """把包级仿真结果包装成类似 FRERDecision 的对象。

    SimpleNamespace 是 Python 标准库里的轻量对象容器：
        obj = SimpleNamespace(a=1)
        obj.a  # 可以像属性一样访问

    这里不用严格 dataclass，是为了兼容 demo/评估里原来读取 decision.xxx 的写法。
    """
    paths = []
    allocations = []
    reliabilities = []
    ordered_events = sorted(
        simulation.events,
        key=lambda event: int(str(event.copy_name).replace("Copy", "") or 0),
    )
    for event in ordered_events:
        paths.append(SimpleNamespace(
            path_nodes=list(event.path_nodes),
            total_delay=float(event.route_delay_ms),
            hop_count=max(len(event.path_nodes) - 1, 0),
        ))
        allocations.append(SimpleNamespace(
            slots=list(event.slots),
            finish_time_ms=float(event.slot_finish_ms),
            feasible=bool(event.allocation_feasible),
            slot_count=len(event.slots),
        ))
        reliabilities.append(event_reliability(event))

    primary = paths[0] if paths else None
    frer_manager = FRERManager()
    combined_reliability = frer_manager.combine_reliabilities(reliabilities)
    overlap_metrics = [
        frer_manager.overlap_metrics(primary, path) if primary is not None else {}
        for path in paths
    ]

    return SimpleNamespace(
        flow=flow,
        should_replicate=len(paths) > 1,
        primary_path=primary,
        backup_paths=paths[1:],
        selected_paths=paths,
        allocations=allocations,
        reliability_estimate=float(combined_reliability),
        resource_cost_slots=int(sum(len(event.slots) for event in simulation.events)),
        deadline_feasible=bool(simulation.delivered and (
            simulation.first_arrival_time_ms is not None
            and simulation.first_arrival_time_ms <= float(flow.deadline)
        )),
        reason="dynamic_online_frer",
        metadata={
            "mode": "dynamic_online",
            "candidate_count": 0,
            "selected_reliabilities": [float(r) for r in reliabilities],
            "selected_overlap_metrics": overlap_metrics,
        },
    )


def simulate_dynamic_frer(env: EnhancedRoutingEnv,
                          agent: TSGNNRouterAgent,
                          flow: Flow,
                          seed: int,
                          enable_random_loss: bool = True,
                          loop_policy: str = "soft"):
    """端到端动态双副本 FRER。

    这个函数从源节点一开始就同时模拟 Primary 和 Backup 两份副本。
    它是早期动态复制方案，不是当前最推荐的“局部触发复制”。
    当前论文主线一般看 simulate_local_frer。
    """
    initial_snapshot = env.get_snapshot()
    packet_id = f"flow-{flow.flow_id}-packet-1"

    env.load_snapshot(initial_snapshot)
    primary_event = simulate_dynamic_copy(
        env=env,
        agent=agent,
        flow=flow,
        copy_index=1,
        packet_id=packet_id,
        rng=Random(seed * 2 + 1),
        enable_random_loss=enable_random_loss,
        loop_policy=loop_policy,
    )

    primary_edges = {
        edge_key(u, v)
        for u, v in zip(primary_event.path_nodes[:-1], primary_event.path_nodes[1:])
    }
    primary_nodes = set(primary_event.path_nodes[1:-1])
    primary_first_hop = None
    if len(primary_event.path_nodes) >= 2:
        primary_first_hop = edge_key(primary_event.path_nodes[0], primary_event.path_nodes[1])

    env.load_snapshot(initial_snapshot)
    backup_event = simulate_dynamic_copy(
        env=env,
        agent=agent,
        flow=flow,
        copy_index=2,
        packet_id=packet_id,
        rng=Random(seed * 2 + 2),
        enable_random_loss=enable_random_loss,
        avoid_edges=primary_edges,
        avoid_nodes=primary_nodes,
        avoid_first_hop=primary_first_hop,
        loop_policy=loop_policy,
    )

    simulation = finalize_frer_simulation(packet_id, [primary_event, backup_event])
    decision = build_dynamic_decision(flow, simulation)
    decision.metadata["loop_policy"] = str(loop_policy)
    env.load_snapshot(initial_snapshot)
    return decision, simulation, initial_snapshot


def local_replication_risk(env: EnhancedRoutingEnv,
                           flow: Flow,
                           next_node: int,
                           link_quality,
                           neighbor_count: int,
                           accumulated_delay: float) -> Tuple[float, Dict[str, float]]:
    """计算“当前节点是否应该触发局部复制”的风险分数。

    风险由五部分组成：
        loss_norm: 下一跳链路丢包率；
        delay_norm: 下一跳链路时延相对 deadline 的比例；
        queue_norm: 下一跳节点队列压力；
        topology_sparsity: 当前邻居数量越少，拓扑越稀疏，风险越高；
        deadline_pressure: 已经消耗的时延越多，剩余 deadline 越紧，风险越高。

    返回 (risk, factors)，factors 用于 trace/画图/解释触发原因。
    """
    loss_norm = float(np.clip(float(link_quality.packet_loss) / 0.15, 0.0, 1.0))
    delay_norm = float(np.clip(float(link_quality.delay) / max(float(flow.deadline) * 0.15, 1e-6), 0.0, 1.0))
    queue_norm = 0.0
    if getattr(env, "node_queue", None) is not None:
        queue_norm = float(np.clip(env.node_queue[int(next_node)] / max(float(env.queue_state_norm), 1e-6), 0.0, 1.0))
    sparsity = 1.0 - float(np.clip(neighbor_count / max(float(env.max_neighbors), 1.0), 0.0, 1.0))
    remaining = max(float(flow.deadline) - float(accumulated_delay), 0.0)
    deadline_pressure = 1.0 - float(np.clip(remaining / max(float(flow.deadline), 1e-6), 0.0, 1.0))

    risk = (
        0.42 * loss_norm
        + 0.18 * delay_norm
        + 0.16 * queue_norm
        + 0.14 * sparsity
        + 0.10 * deadline_pressure
    )
    return float(np.clip(risk, 0.0, 1.0)), {
        "loss_norm": loss_norm,
        "delay_norm": delay_norm,
        "queue_norm": queue_norm,
        "topology_sparsity": sparsity,
        "deadline_pressure": deadline_pressure,
    }


def merge_prefix_with_branch(prefix_nodes: List[int],
                             prefix_trace: List[Dict[str, object]],
                             prefix_slots: List[Tuple[int, int, int]],
                             prefix_delay: float,
                             branch: PacketCopyEvent) -> PacketCopyEvent:
    """把复制点之前的公共前缀和复制点之后的分支路径合并。

    局部 FRER 的两个副本不是从源节点就分开：
        source -> ... -> replication_node 是公共前缀；
        replication_node 之后才分成 primary_branch 和 backup_branch。

    因此最终画图/统计时，需要把公共前缀拼回每个分支事件。
    """
    merged_nodes = list(prefix_nodes[:-1]) + list(branch.path_nodes)
    merged_trace = list(prefix_trace) + list(branch.hop_trace)
    merged_slots = list(prefix_slots)
    slot_offset = len(prefix_slots)
    for u, v, slot in branch.slots:
        merged_slots.append((int(u), int(v), int(slot) + slot_offset))

    route_delay = float(prefix_delay + branch.route_delay_ms)
    slot_finish = float(len(merged_slots))
    arrival = route_delay + slot_finish if branch.delivered else None
    return PacketCopyEvent(
        copy_name=branch.copy_name,
        packet_id=branch.packet_id,
        path_role=branch.path_role,
        path_nodes=merged_nodes,
        route_delay_ms=route_delay,
        slot_finish_ms=slot_finish,
        arrival_time_ms=arrival,
        slots=merged_slots,
        allocation_feasible=branch.allocation_feasible,
        delivered=branch.delivered,
        lost=branch.lost,
        lost_hop=branch.lost_hop,
        loss_probability=branch.loss_probability,
        destination_action=branch.destination_action,
        hop_trace=merged_trace,
    )


def simulate_local_frer(env: EnhancedRoutingEnv,
                        agent: TSGNNRouterAgent,
                        flow: Flow,
                        seed: int,
                        enable_random_loss: bool = True,
                        risk_threshold: float = 0.35,
                        min_replication_hop: int = 1,
                        max_backup_extra_hops: Optional[int] = None,
                        loop_policy: str = "soft"):
    """局部风险感知 FRER 主流程。

    这是当前第二阶段最重要的函数。

    执行过程：
        1. 从 source 开始，主包按 TS-GNN 模型动态逐跳前进；
        2. 每一步先评估下一跳风险 local_replication_risk；
        3. 如果风险超过 risk_threshold，并且满足最小跳数/有备用邻居等条件，
           就在当前节点记录 replication_snapshot，触发复制；
        4. 主副本从复制点继续走原本已选中的下一跳；
        5. 备用副本从同一个复制点开始，避开主副本边/节点/第一跳，动态找另一条路；
        6. 两个分支都拼回公共前缀后，交给 finalize_frer_simulation 做首达接收和消重。
    """
    # 保存进入函数时的完整环境快照。
    # 这样函数结束前可以恢复环境，避免本次仿真改变外部环境状态。
    initial_snapshot = env.get_snapshot()

    # packet_id 是 FRER 消重的关键：多个副本拥有同一个 packet_id。
    # 目的端第一个到达的 packet_id 被接受，后续相同 packet_id 被丢弃。
    packet_id = f"flow-{flow.flow_id}-packet-1"

    # 给“复制触发前的主包前缀传输”准备随机数发生器。
    # seed * 3 + 7 是为了和主分支/备用分支使用不同随机序列，避免相关性太强。
    rng = Random(seed * 3 + 7)

    # prefix_nodes 记录从源节点到复制点之前已经走过的公共路径。
    # 如果后面触发复制，主副本和备用副本都会共享这段前缀。
    prefix_nodes = [int(env.current_node)]

    # prefix_trace 记录公共前缀上每一跳的详细信息：
    # 坐标、距离、链路是否连通、丢包率、随机采样、风险分数、模型 Q 值等。
    prefix_trace: List[Dict[str, object]] = []

    # prefix_slots 是一个轻量时隙记录：
    # (from_node, to_node, hop_index)，表示前缀第 hop_index 跳占用一个逻辑时隙。
    prefix_slots: List[Tuple[int, int, int]] = []

    # prefix_delay 是触发复制前已经累计的链路传播/传输时延。
    prefix_delay = 0.0

    # 以下变量在“真正触发复制”时才会被赋值。
    # 如果循环结束后 replication_snapshot 仍为 None，说明没有触发局部复制。
    replication_node = None
    replication_hop = None
    replication_risk = 0.0
    replication_risk_factors: Dict[str, float] = {}
    replication_snapshot = None
    replication_position = None

    # 触发复制时，主包已经通过模型选好了下一跳 action。
    # 复制后主副本应该继续走这个 action，因此这里保存为 forced_primary_action。
    forced_primary_action = None

    # 第一阶段：在触发复制前，只有一个主包沿 TS-GNN 动态逐跳前进。
    # 每一跳都先选择下一跳，再计算这条下一跳链路的风险，决定是否在当前节点复制。
    for hop_index in range(int(env.max_steps)):
        current = int(env.current_node)

        # 如果还没触发复制就已经到达目的端，说明本次传输无需 FRER。
        if current == int(flow.destination):
            # 在触发复制之前就到达目的端，说明这次不需要 FRER。
            # 这里构造一个只有 Copy1 的事件，然后统一交给 finalize_frer_simulation 处理。
            event = PacketCopyEvent(
                copy_name="Copy1",
                packet_id=packet_id,
                path_role="Primary",
                path_nodes=list(prefix_nodes),
                route_delay_ms=float(prefix_delay),
                slot_finish_ms=float(len(prefix_slots)),
                arrival_time_ms=float(prefix_delay + len(prefix_slots)),
                slots=list(prefix_slots),
                allocation_feasible=True,
                delivered=True,
                lost=False,
                destination_action="PENDING_ELIMINATION",
                hop_trace=list(prefix_trace),
            )
            simulation = finalize_frer_simulation(packet_id, [event])
            decision = build_dynamic_decision(flow, simulation)
            decision.reason = "local_frer_not_triggered_arrived"

            # metadata 用于 demo/评估/画图读取模式和触发状态。
            decision.metadata.update({"mode": "local_risk_aware", "replication_triggered": False, "loop_policy": str(loop_policy)})

            # 恢复环境，保证调用者看到的 env 仍是进入函数前的状态。
            env.load_snapshot(initial_snapshot)
            return decision, simulation, initial_snapshot

        # 先用第一阶段模型选出“如果不复制，下一跳会走哪里”。
        # 此时 avoid_edges/avoid_nodes 都为空，因为复制还没有发生，不需要避开主路径。
        # visited_nodes=set(prefix_nodes) 用于环路控制，recent_blocked_nodes 用于避免立刻回退。
        selected = select_dynamic_action(
            env=env,
            agent=agent,
            visited_nodes=set(prefix_nodes),
            avoid_edges=set(),
            avoid_nodes=set(),
            avoid_first_hop=None,
            hop_index=hop_index,
            destination=int(flow.destination),
            loop_policy=loop_policy,
            recent_blocked_nodes={prefix_nodes[-2]} if len(prefix_nodes) >= 2 else set(),
        )
        if selected is None:
            # 没有可选下一跳，主包无法继续。
            # 这里先跳出循环，后面会统一走 replication_snapshot is None 的失败处理。
            break

        # selected 是 select_dynamic_action 返回的四元组：
        #   action: 环境 step 需要的动作编号；
        #   next_node: 这个动作对应的下一跳节点；
        #   link_quality: 当前节点到下一跳的链路质量估计；
        #   action_info: 模型 Q 值和惩罚项等解释信息。
        action, next_node, link_quality, action_info = selected

        # _cached_action_neighbors 是环境在 prepare_decision_observation 里缓存的候选邻居。
        # neighbor_count 表示当前可选邻居数量。
        obs_mask = getattr(env, "_cached_action_neighbors", []) or []
        neighbor_count = len(obs_mask)

        # alternative_count 表示除了当前选中的下一跳外，还有没有其他邻居可作为备用方向。
        # 如果没有备选邻居，就算风险高也不触发复制，因为备用副本没地方绕。
        alternative_count = max(0, neighbor_count - 1)

        # 对这个即将使用的下一跳计算局部风险。
        # 风险因素包括：链路丢包、链路时延、下一跳队列、邻居稀疏程度、deadline 压力。
        risk, risk_factors = local_replication_risk(
            env=env,
            flow=flow,
            next_node=next_node,
            link_quality=link_quality,
            neighbor_count=neighbor_count,
            accumulated_delay=prefix_delay,
        )

        # 局部复制触发条件：
        #   1. alternative_count > 0：当前节点至少还有别的邻居可用于备用路径；
        #   2. risk >= risk_threshold：下一跳链路风险足够高；
        #   3. hop_index >= min_replication_hop：避免太靠近源节点就复制；
        #   4. current 不是源节点/目的节点：局部复制发生在中间节点。
        should_trigger = (
            alternative_count > 0
            and risk >= float(risk_threshold)
            and hop_index >= int(min_replication_hop)
            and current != int(flow.source)
            and current != int(flow.destination)
        )
        if should_trigger:
            # 复制点不是源节点，也不是目的节点；保存当前环境快照，
            # 后面主副本和备用副本都从这个快照各自继续仿真。
            replication_node = current
            replication_hop = hop_index
            replication_risk = risk
            replication_risk_factors = risk_factors

            # replication_snapshot 保存“复制发生那一刻”的环境状态。
            # 主副本和备用副本都要从同一个状态开始，才是公平的。
            replication_snapshot = env.get_snapshot()

            # 复制节点坐标用于 demo 图上标黄色菱形复制点。
            replication_position = [
                float(env.node_positions[current][0]),
                float(env.node_positions[current][1]),
            ]

            # 主副本第一跳继续执行触发前已经选好的 action；
            # 备用副本才会基于避让约束重新选择另一条后续路径。
            forced_primary_action = int(action)
            break

        # 如果本跳没有触发复制，则主包真的沿 action 走这一跳。
        # 先确保环境的连通矩阵已经刷新。
        if getattr(env, "_connectivity_mask", None) is None:
            env._refresh_topology_cache()

        # connected 表示当前节点到 next_node 在当前拓扑下是否实际连通。
        connected = bool(env._connectivity_mask[current, int(next_node)])

        # 记录传输时两个节点的位置，用于 trace 和画图。
        from_pos = env.node_positions[current].copy()
        to_pos = env.node_positions[int(next_node)].copy()
        distance = float(np.linalg.norm(from_pos - to_pos))

        # 如果链路连通，就使用 link_quality 给出的 packet_loss/delay；
        # 如果不连通，认为 hop_loss=1.0，本跳必丢。
        hop_loss = float(np.clip(link_quality.packet_loss, 0.0, 1.0)) if connected else 1.0
        hop_delay = float(link_quality.delay) if connected else 0.0

        # enable_random_loss=True 时，用 sample < hop_loss 模拟随机丢包；
        # enable_random_loss=False 时，只要 connected=True 就不会随机丢。
        sample = rng.random()
        hop_lost = (not connected) or bool(enable_random_loss and sample < hop_loss)

        # 累加公共前缀时延、时隙和节点路径。
        # 注意：先把这一跳记入 prefix，再判断是否丢包，这样 trace 里能看到丢在哪一跳。
        prefix_delay += hop_delay
        prefix_slots.append((current, int(next_node), hop_index))
        prefix_nodes.append(int(next_node))

        # 把本跳详细信息写入 trace。
        # **action_info 是 Python 字典展开语法，会把 action_info 里的键值对合并进这个 dict。
        prefix_trace.append({
            "step": hop_index,
            "from": current,
            "to": int(next_node),
            "from_pos": [float(from_pos[0]), float(from_pos[1])],
            "to_pos": [float(to_pos[0]), float(to_pos[1])],
            "connected": connected,
            "distance_m": distance,
            "delay_ms": hop_delay,
            "packet_loss": hop_loss,
            "random_sample": sample,
            "delivered": not hop_lost,
            "risk_score": risk,
            "risk_factors": risk_factors,
            **action_info,
        })

        if hop_lost:
            # 如果在触发复制前就丢了，则 FRER 没有机会生效。
            # 这种情况输出单副本失败结果，reason 标成 local_frer_lost_before_trigger。
            event = PacketCopyEvent(
                copy_name="Copy1",
                packet_id=packet_id,
                path_role="Primary",
                path_nodes=list(prefix_nodes),
                route_delay_ms=float(prefix_delay),
                slot_finish_ms=float(len(prefix_slots)),
                arrival_time_ms=None,
                slots=list(prefix_slots),
                allocation_feasible=True,
                delivered=False,
                lost=True,
                lost_hop=(current, int(next_node)),
                loss_probability=hop_loss,
                destination_action="LOST_BEFORE_REPLICATION",
                hop_trace=list(prefix_trace),
            )
            simulation = finalize_frer_simulation(packet_id, [event])
            decision = build_dynamic_decision(flow, simulation)
            decision.reason = "local_frer_lost_before_trigger"
            decision.metadata.update({"mode": "local_risk_aware", "replication_triggered": False, "loop_policy": str(loop_policy)})
            env.load_snapshot(initial_snapshot)
            return decision, simulation, initial_snapshot

        # 本跳没有丢包，才真正推进环境状态。
        # env.step 会更新 current_node、路径历史、累计奖励/时延等环境内部状态。
        _, _, done, info = env.step(int(action), return_state=False)

        # 如果环境报告 done，但当前节点不是目的节点，说明是失败终止，例如超时/无效状态。
        # 后面会统一进入未触发复制的失败处理。
        if done and int(env.current_node) != int(flow.destination):
            break

    if replication_snapshot is None:
        # 跑完也没触发复制，并且没有成功到达目的端，记录为未触发导致失败。
        # 这里也只构造 Copy1，因为没有复制点，自然没有 Backup 副本。
        event = PacketCopyEvent(
            copy_name="Copy1",
            packet_id=packet_id,
            path_role="Primary",
            path_nodes=list(prefix_nodes),
            route_delay_ms=float(prefix_delay),
            slot_finish_ms=float(len(prefix_slots)),
            arrival_time_ms=None,
            slots=list(prefix_slots),
            allocation_feasible=True,
            delivered=False,
            lost=True,
            lost_hop=None,
            loss_probability=0.0,
            destination_action="NO_LOCAL_REPLICATION_TRIGGER",
            hop_trace=list(prefix_trace),
        )
        simulation = finalize_frer_simulation(packet_id, [event])
        decision = build_dynamic_decision(flow, simulation)
        decision.reason = "local_frer_not_triggered_failed"
        decision.metadata.update({"mode": "local_risk_aware", "replication_triggered": False, "loop_policy": str(loop_policy)})
        env.load_snapshot(initial_snapshot)
        return decision, simulation, initial_snapshot

    # 第二阶段：已经触发复制。
    # 先恢复到复制发生那一刻的环境状态，开始模拟主副本后续分支。
    env.load_snapshot(replication_snapshot)
    # 主副本从复制点继续走，第一跳强制使用触发前已选择的 action。
    primary_branch = simulate_dynamic_copy(
        env=env,
        agent=agent,
        flow=flow,
        copy_index=1,
        packet_id=packet_id,
        rng=Random(seed * 3 + 11),
        enable_random_loss=enable_random_loss,
        forced_first_action=forced_primary_action,
        initial_visited_nodes=set(prefix_nodes),
        loop_policy=loop_policy,
        max_steps=max(1, int(env.max_steps) - int(replication_hop or 0)),
    )

    # 根据主副本“复制点之后”的分支路径，提取需要让备用副本避开的边、节点、第一跳。
    # 这些不是硬禁止，而是在 select_dynamic_action 中作为惩罚项影响备用副本选路。
    primary_edges = {
        edge_key(u, v)
        for u, v in zip(primary_branch.path_nodes[:-1], primary_branch.path_nodes[1:])
    }
    primary_nodes = set(primary_branch.path_nodes[1:-1])
    primary_first_hop = None
    if len(primary_branch.path_nodes) >= 2:
        primary_first_hop = edge_key(primary_branch.path_nodes[0], primary_branch.path_nodes[1])

    # 备用副本最多能走多少步。
    # 默认最多走剩余 max_steps；如果设置 max_backup_extra_hops，则限制备用路径不要比主分支绕太多。
    backup_max_steps = max(1, int(env.max_steps) - int(replication_hop or 0))
    if max_backup_extra_hops is not None and primary_branch.delivered:
        primary_branch_hops = max(len(primary_branch.path_nodes) - 1, 0)
        backup_max_steps = max(1, min(backup_max_steps, primary_branch_hops + int(max_backup_extra_hops)))

    # 再次恢复到同一个复制点快照，开始模拟备用副本。
    # 这样备用副本不是接在主副本走完后的状态上，而是和主副本并行地从复制点出发。
    env.load_snapshot(replication_snapshot)
    # 备用副本从同一个复制点开始，但避开主副本后续路径，形成更有价值的冗余。
    backup_branch = simulate_dynamic_copy(
        env=env,
        agent=agent,
        flow=flow,
        copy_index=2,
        packet_id=packet_id,
        rng=Random(seed * 3 + 12),
        enable_random_loss=enable_random_loss,
        avoid_edges=primary_edges,
        avoid_nodes=primary_nodes,
        avoid_first_hop=primary_first_hop,
        initial_visited_nodes=set(prefix_nodes),
        loop_policy=loop_policy,
        max_steps=backup_max_steps,
    )

    # 分支仿真只包含复制点之后的路径，这里把源节点到复制点的公共前缀拼回去。
    # 拼回后，primary_event/backup_event 都是完整的 source -> destination 尝试。
    primary_event = merge_prefix_with_branch(prefix_nodes, prefix_trace, prefix_slots, prefix_delay, primary_branch)
    backup_event = merge_prefix_with_branch(prefix_nodes, prefix_trace, prefix_slots, prefix_delay, backup_branch)

    # 对两个完整副本事件做目的端消重：
    #   第一个到达的 packet_id -> ACCEPT；
    #   后续同 packet_id -> DROP_DUPLICATE；
    #   都没到达 -> delivered=False。
    simulation = finalize_frer_simulation(packet_id, [primary_event, backup_event])

    # 把 simulation 包装成 decision，便于外部统一读取 primary_path、backup_paths、可靠性等字段。
    decision = build_dynamic_decision(flow, simulation)
    decision.reason = "local_risk_aware_frer"

    # 重新计算复制点之后的主备分支重叠率。
    # 注意这里不比较公共前缀，因为公共前缀在局部复制前本来就必然相同。
    frer_manager = FRERManager()
    branch_paths = []
    rep_idx = int(replication_hop)
    for path in decision.selected_paths:
        nodes = list(path.path_nodes)
        branch_nodes = nodes[rep_idx:] if 0 <= rep_idx < len(nodes) else nodes
        branch_paths.append(SimpleNamespace(path_nodes=branch_nodes))
    if branch_paths:
        decision.metadata["selected_overlap_metrics"] = [
            frer_manager.overlap_metrics(branch_paths[0], path)
            for path in branch_paths
        ]

    # 写入本次局部 FRER 的关键元数据。
    # demo、批量评估和论文图都会读取这些字段。
    decision.metadata.update({
        "mode": "local_risk_aware",
        "replication_triggered": True,
        "replication_node": int(replication_node),
        "replication_hop": int(replication_hop),
        "replication_position": replication_position,
        "replication_risk": float(replication_risk),
        "replication_risk_factors": replication_risk_factors,
        "risk_threshold": float(risk_threshold),
        "min_replication_hop": int(min_replication_hop),
        "max_backup_extra_hops": "" if max_backup_extra_hops is None else int(max_backup_extra_hops),
        "loop_policy": str(loop_policy),
    })

    # 退出前恢复初始环境状态，保证这个函数是“无副作用”的仿真函数。
    env.load_snapshot(initial_snapshot)
    return decision, simulation, initial_snapshot
