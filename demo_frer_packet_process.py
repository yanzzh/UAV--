"""Demonstrate one FRER packet replication and elimination process.

本文件用于“单个数据包的可视化演示”，适合论文里画过程图：

    Flow 业务流
        -> 局部风险触发复制 / 源端复制 / 静态路径复制
        -> 主副本和备用副本分别传输
        -> 目的端接收首达副本并消除重复副本

它和 evaluate_dynamic_frer.py 的区别：
    - demo 追求过程清楚、图好看，会在多个 seed 里找一个合适示例；
    - evaluate 追求统计公平，会把所有 seed 都纳入结果。

当前论文主线建议使用 mode="local"。
mode="dynamic" 和 mode="static" 保留为对比/历史方案。
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from common.flow import Flow
from stage2_frer.frer_manager import FRERManager
from stage2_frer.frer_packet_simulator import FRERPacketSimulator
from stage2_frer.mp_gnn_router import MultiPathGNNRouter
from stage1_routing.ts_gnn_router import TSGNNRouterAgent
import stage2_frer.dynamic_frer_simulator as frer_core


# ===================
# Unified Demo Config
# ===================
# Edit this block for normal demo runs. Command-line arguments can still
# override these values when you want a one-off example.
DEMO_CONFIG = {
    # 统一 demo 配置区：日常画图优先改这里。
    # 命令行参数仍可覆盖这些值，适合临时试一组例子。
    # None means: automatically use the latest ts_gnn_router_* experiment.
    "experiment_dir": None,
    "checkpoint_name": "final_model.pth",  # final_model.pth / best_model.pth

    # "local" = local risk-aware copy; "dynamic" = source-based dynamic copy;
    # "static" = old static candidate-path demo.
    "mode": "local",
    "max_attempts": 50,

    # Local FRER parameters.
    "risk_threshold": 0.35,
    "min_replication_hop": 1,
    # -1 disables the limit; otherwise backup_hops <= primary_hops + value.
    "max_backup_extra_hops": -1,

    # Demo defaults to hard for clean simple-path figures.
    # Use "soft" to match evaluate_dynamic_frer.py main experiments.
    "loop_policy": "hard",

    # Fixed seed_offset keeps figures reproducible.
    "seed_offset": 0,
    # True chooses a time-based seed offset each run.
    "random_seed_offset": True,

    # True = simulate stochastic per-hop packet loss.
    # False = deterministic demo that more often shows duplicate elimination.
    "random_loss_enabled": False,

    # None means: runs/frer_packet_demo/<timestamp>
    "output_dir": None,
}


def find_latest_experiment(script_dir: str, prefix: str = "ts_gnn_router_") -> Optional[str]:
    """寻找最新训练实验目录。

    Optional[str] 表示可能返回字符串，也可能返回 None。
    sorted(candidates)[-1] 利用实验目录名中的时间戳，取最后一个作为最新实验。
    """
    experiments_dir = os.path.join(script_dir, "experiments")
    if not os.path.isdir(experiments_dir):
        return None

    candidates = [
        os.path.join(experiments_dir, name)
        for name in os.listdir(experiments_dir)
        if name.startswith(prefix) and os.path.isdir(os.path.join(experiments_dir, name))
    ]
    if not candidates:
        return None
    return sorted(candidates)[-1]


def load_config(config_path: str) -> Tuple[Dict, Dict]:
    """读取训练时保存的 config.json。

    返回 (env_config, agent_config)。
    ServiceClass 在 JSON 里是字符串，加载后要转回枚举对象。
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    env_config = config["env_config"]
    if isinstance(env_config.get("service_class"), str):
        env_config["service_class"] = ServiceClass[env_config["service_class"]]
    return env_config, config.get("agent_config", {})


def path_nodes(path) -> List[int]:
    """统一读取路径节点，兼容 list 和带 path_nodes 属性的路径对象。"""
    if hasattr(path, "path_nodes"):
        return list(path.path_nodes)
    return list(path)


def path_delay(path) -> float:
    """读取路径总时延；没有 total_delay 属性时返回 0。"""
    return float(getattr(path, "total_delay", 0.0))


def format_path(nodes: List[int]) -> str:
    """把 [0, 3, 8] 格式化成 '0 -> 3 -> 8'，用于打印。"""
    return " -> ".join(str(node) for node in nodes)


def hop_distance(env: EnhancedRoutingEnv, u: int, v: int) -> float:
    """计算两个节点当前坐标下的欧氏距离。"""
    return float(np.linalg.norm(env.node_positions[int(u)] - env.node_positions[int(v)]))


def hop_is_connected(env: EnhancedRoutingEnv, u: int, v: int) -> bool:
    """判断 u-v 当前是否在通信范围内。"""
    if getattr(env, "_connectivity_mask", None) is None:
        env._refresh_topology_cache()
    return bool(env._connectivity_mask[int(u), int(v)])


def path_link_stats(env: EnhancedRoutingEnv, nodes: List[int]) -> Tuple[int, float]:
    """统计路径中无效链路数量和最大跳距。"""
    invalid_count = 0
    max_distance = 0.0
    for u, v in zip(nodes[:-1], nodes[1:]):
        distance = hop_distance(env, u, v)
        max_distance = max(max_distance, distance)
        if not hop_is_connected(env, u, v):
            invalid_count += 1
    return invalid_count, max_distance


def build_demo_flow(env: EnhancedRoutingEnv, flow_id: int = 1) -> Flow:
    """构造 demo 使用的控制流。

    为了让 FRER 过程更容易触发，demo 固定使用高优先级 control flow。
    源/目的节点和 deadline 直接来自当前环境。
    """
    return Flow(
        flow_id=flow_id,
        source=int(env.source),
        destination=int(env.destination),
        deadline=float(env.deadline),
        priority=3,
        bandwidth=5.0,
        packet_size=12000,
        flow_type="control",
        reliability_target=0.98,
        max_replication_degree=2,
        period_ms=20.0,
    )


def find_dynamic_frer_demo(env, agent, max_attempts: int = 50, enable_random_loss: bool = True,
                           seed_offset: int = 0, loop_policy: str = "hard"):
    """寻找一个“源端动态复制”的展示样例。

    dynamic 模式从源节点一开始就复制两个副本；
    每个副本都用训练模型动态逐跳推理。
    这是对比方案，不是当前主线。
    """
    best = None
    last = None
    for seed in range(max_attempts):
        topology_seed = int(seed_offset) + seed
        np.random.seed(topology_seed)
        env.reset()
        flow = build_demo_flow(env, flow_id=topology_seed + 1)
        decision, simulation, snapshot = frer_core.simulate_dynamic_frer(
            env,
            agent,
            flow,
            seed=topology_seed,
            enable_random_loss=enable_random_loss,
            loop_policy=loop_policy,
        )
        events = sorted(
            simulation.events,
            key=lambda event: int(str(event.copy_name).replace("Copy", "") or 0),
        )
        paths = [event.path_nodes for event in events]
        repeat_count = sum(len(nodes) - len(set(nodes)) for nodes in paths)
        total_hops = sum(max(len(nodes) - 1, 0) for nodes in paths)
        overlap_metrics = FRERManager().overlap_metrics(paths[0], paths[1]) if len(paths) >= 2 else {}
        same_first_hop = int(bool(overlap_metrics.get("same_first_hop", 0.0)))
        edge_overlap = float(overlap_metrics.get("edge_overlap", 0.0))
        node_overlap = float(overlap_metrics.get("node_overlap", 0.0))
        duplicate_penalty = 0 if simulation.duplicate_packets > 0 else 1000
        delivery_penalty = 0 if simulation.delivered else 10000
        loss_penalty = simulation.lost_copies * 500
        diversity_penalty = same_first_hop * 5000 + edge_overlap * 1500 + node_overlap * 600
        # 分数越小越适合展示：优先选择投递成功、有消重、无丢包、路径差异大的例子。
        score = delivery_penalty + duplicate_penalty + loss_penalty + diversity_penalty + repeat_count * 100 + total_hops
        candidate = (score, repeat_count, total_hops, topology_seed, flow, decision, simulation, snapshot)
        last = candidate

        if best is None or candidate[:3] < best[:3]:
            best = candidate
        if (
            simulation.duplicate_packets > 0
            and simulation.lost_copies == 0
            and repeat_count == 0
            and same_first_hop == 0
            and edge_overlap <= 0.05
        ):
            break

    chosen = best or last
    if chosen is None:
        return None, None, None, None
    _, _, _, seed, flow, decision, simulation, snapshot = chosen
    env.load_snapshot(snapshot)
    return seed, flow, decision, simulation


def find_local_frer_demo(env, agent, max_attempts: int = 50, enable_random_loss: bool = True,
                         seed_offset: int = 0, risk_threshold: float = 0.35,
                         min_replication_hop: int = 1,
                         max_backup_extra_hops: Optional[int] = None,
                         loop_policy: str = "hard"):
    """寻找一个“局部风险触发复制”的展示样例。

    local 模式是当前主线：
        主包先沿模型选出的路径前进；
        某一跳风险高时，在当前节点触发复制；
        主副本继续原方向，备用副本从复制点另寻路径。
    """
    best = None
    last = None
    for seed in range(max_attempts):
        topology_seed = int(seed_offset) + seed
        np.random.seed(topology_seed)
        env.reset()
        flow = build_demo_flow(env, flow_id=topology_seed + 1)
        decision, simulation, snapshot = frer_core.simulate_local_frer(
            env,
            agent,
            flow,
            seed=topology_seed,
            enable_random_loss=enable_random_loss,
            risk_threshold=risk_threshold,
            min_replication_hop=min_replication_hop,
            max_backup_extra_hops=max_backup_extra_hops,
            loop_policy=loop_policy,
        )
        events = sorted(
            simulation.events,
            key=lambda event: int(str(event.copy_name).replace("Copy", "") or 0),
        )
        paths = [event.path_nodes for event in events]
        repeat_count = sum(len(nodes) - len(set(nodes)) for nodes in paths)
        total_hops = sum(max(len(nodes) - 1, 0) for nodes in paths)
        triggered = int(bool(decision.metadata.get("replication_triggered", False)))
        duplicate_penalty = 0 if simulation.duplicate_packets > 0 else 1000
        delivery_penalty = 0 if simulation.delivered else 10000
        trigger_penalty = 0 if triggered else 2000
        loss_penalty = simulation.lost_copies * 500
        # 分数越小越好：优先找触发复制、两个副本都到达并产生消重的例子。
        score = delivery_penalty + duplicate_penalty + trigger_penalty + loss_penalty + repeat_count * 80 + total_hops
        candidate = (score, repeat_count, total_hops, topology_seed, flow, decision, simulation, snapshot)
        last = candidate

        if best is None or candidate[:3] < best[:3]:
            best = candidate
        if triggered and simulation.duplicate_packets > 0 and simulation.lost_copies == 0 and repeat_count == 0:
            break

    chosen = best or last
    if chosen is None:
        return None, None, None, None
    _, _, _, seed, flow, decision, simulation, snapshot = chosen
    env.load_snapshot(snapshot)
    return seed, flow, decision, simulation


def find_replicated_decision(env, agent, router, max_attempts: int = 50, enable_random_loss: bool = True, seed_offset: int = 0):
    """寻找旧版静态 FRER 展示样例。

    这里会调用 MultiPathGNNRouter.plan_flow_frer 先规划完整主/备路径，
    再用 FRERPacketSimulator 模拟传输。保留它是为了对比，不是当前主线。
    """
    best = None
    last = None
    for seed in range(max_attempts):
        topology_seed = int(seed_offset) + seed
        np.random.seed(topology_seed)
        env.reset()
        flow = build_demo_flow(env, flow_id=topology_seed + 1)
        decision = router.plan_flow_frer(env, agent, flow)
        snapshot = env.get_snapshot()
        last = (topology_seed, flow, decision, snapshot)
        if not decision.should_replicate or len(decision.selected_paths) < 2:
            continue

        simulation = FRERPacketSimulator(seed=topology_seed).simulate_decision(
            env,
            decision,
            packet_id=f"flow-{flow.flow_id}-packet-1",
            enable_random_loss=enable_random_loss,
        )
        paths = [path_nodes(path) for path in decision.selected_paths]
        repeat_count = sum(len(nodes) - len(set(nodes)) for nodes in paths)
        total_hops = sum(max(len(nodes) - 1, 0) for nodes in paths)
        max_hops = max(max(len(nodes) - 1, 0) for nodes in paths)
        delivery_penalty = 0 if simulation.delivered else 10000
        duplicate_penalty = 0 if simulation.duplicate_packets > 0 else 1000
        score = delivery_penalty + duplicate_penalty + repeat_count * 100 + total_hops
        candidate = (score, repeat_count, total_hops, max_hops, topology_seed, flow, decision, snapshot)

        if best is None or candidate[:4] < best[:4]:
            best = candidate
        if simulation.duplicate_packets > 0 and repeat_count == 0 and max_hops <= 14:
            break

    if best is not None:
        _, _, _, _, seed, flow, decision, snapshot = best
        env.load_snapshot(snapshot)
        return seed, flow, decision
    if last is not None:
        seed, flow, decision, snapshot = last
        env.load_snapshot(snapshot)
        return seed, flow, decision
    return None, None, None


def simulate_elimination(env, decision, seed: int = 0, enable_random_loss: bool = True):
    """对静态 FRERDecision 做包级复制/消重仿真。"""
    simulator = FRERPacketSimulator(seed=seed)
    return simulator.simulate_decision(
        env,
        decision,
        packet_id=f"flow-{decision.flow.flow_id}-packet-1",
        enable_random_loss=enable_random_loss,
    )


def write_trace(output_dir: str, env, flow, decision, simulation, seed: int, enable_random_loss: bool = True) -> str:
    """写出单包 FRER 过程 trace。

    同时生成：
        frer_packet_trace.txt：人读的文字版过程；
        frer_packet_trace.json：程序可读的结构化过程。

    trace 里会记录复制点、风险因子、每条路径、每一跳随机采样、目的端消重结果。
    """
    os.makedirs(output_dir, exist_ok=True)
    trace_path = os.path.join(output_dir, "frer_packet_trace.txt")
    events = simulation.event_dicts()
    mode = decision.metadata.get("mode", "static_paths")
    # 字典推导式：把事件列表转成 copy_name -> event，方便通过 Copy1/Copy2 快速查找。
    event_by_copy = {event["copy"]: event for event in events}

    lines = [
        "FRER packet replication/elimination demo",
        "=" * 72,
        f"Topology seed attempt: {seed}",
        f"Flow: id={flow.flow_id}, type={flow.flow_type}, priority={flow.priority}, "
        f"deadline={flow.deadline:.2f}ms, packet_size={flow.packet_size} bits",
        f"Source node: {flow.source}",
        f"Destination node: {flow.destination}",
        f"Replication point: node {decision.metadata.get('replication_node', flow.source)} "
        f"({'local risk-aware trigger' if decision.metadata.get('replication_triggered', False) else 'source or not triggered'})",
        f"Elimination point: node {flow.destination} (FRER duplicate elimination at destination)",
        f"Routing mode: {mode}",
        f"FRER decision: should_replicate={decision.should_replicate}, reason={decision.reason}",
        f"Candidate paths: {decision.metadata.get('candidate_count', 0)}",
        f"Selected reliability estimate: {decision.reliability_estimate:.6f}",
        f"Resource cost slots: {decision.resource_cost_slots}",
        f"Random per-hop loss simulation: {'enabled' if enable_random_loss else 'disabled'}",
        f"Packet delivered: {simulation.delivered}",
        f"Accepted packets: {simulation.accepted_packets}",
        f"Duplicate packets eliminated: {simulation.duplicate_packets}",
        f"Lost copies: {simulation.lost_copies}/{simulation.transmitted_copies}",
        f"Local replication triggered: {bool(decision.metadata.get('replication_triggered', False))}",
    ]
    if decision.metadata.get("replication_triggered", False):
        lines.extend([
            f"Replication node: {decision.metadata.get('replication_node')}",
            f"Replication hop: {decision.metadata.get('replication_hop')}",
            f"Replication risk score: {float(decision.metadata.get('replication_risk', 0.0)):.4f}",
            f"Replication risk factors: {decision.metadata.get('replication_risk_factors', {})}",
        ])
    lines.extend([
        "",
        "Selected paths",
        "-" * 72,
    ])

    reliabilities = decision.metadata.get("selected_reliabilities", [])
    for idx, path in enumerate(decision.selected_paths, start=1):
        nodes = path_nodes(path)
        role = "Primary" if idx == 1 else f"Backup{idx - 1}"
        copy_event = event_by_copy.get(f"Copy{idx}", {})
        if mode in {"dynamic_online", "local_risk_aware"}:
            # 动态模式下链路状态以 hop_trace 中真实传输时记录为准。
            hop_trace = copy_event.get("hop_trace", [])
            invalid_links = sum(1 for hop in hop_trace if not bool(hop.get("connected", False)))
            max_hop_distance = max([float(hop.get("distance_m", 0.0)) for hop in hop_trace] or [0.0])
        else:
            invalid_links, max_hop_distance = path_link_stats(env, nodes)
        reliability = reliabilities[idx - 1] if idx - 1 < len(reliabilities) else None
        overlap_metrics = decision.metadata.get("selected_overlap_metrics", [])
        overlap = overlap_metrics[idx - 1] if idx - 1 < len(overlap_metrics) else None
        allocation = decision.allocations[idx - 1] if idx - 1 < len(decision.allocations) else None
        lines.append(f"{role}: {format_path(nodes)}")
        lines.append(
            f"  route_delay={path_delay(path):.2f}ms, hops={max(len(nodes) - 1, 0)}, "
            f"invalid_links={invalid_links}, max_hop_distance_at_tx={max_hop_distance:.2f}m, "
            f"comm_range={float(env.comm_range):.2f}m"
        )
        if reliability is not None:
            lines.append(f"  reliability={float(reliability):.6f}")
        if overlap is not None:
            lines.append(
                f"  overlap_to_primary: node={float(overlap.get('node_overlap', 0.0)):.2%}, "
                f"edge={float(overlap.get('edge_overlap', 0.0)):.2%}, "
                f"same_first_hop={bool(overlap.get('same_first_hop', False))}, "
                f"same_last_hop={bool(overlap.get('same_last_hop', False))}"
            )
        if allocation is not None:
            lines.append(
                f"  slots={getattr(allocation, 'slots', [])}, "
                f"finish={float(getattr(allocation, 'finish_time_ms', 0.0)):.2f}ms, "
                f"feasible={bool(getattr(allocation, 'feasible', False))}"
            )

    lines.extend([
        "",
        "Packet copy arrival and elimination order",
        "-" * 72,
    ])
    for event in events:
        arrival = event["arrival_time_ms"]
        arrival_text = "not arrived" if arrival is None else f"{float(arrival):.2f}ms"
        lost_text = ""
        if event.get("lost"):
            lost_text = f", lost_hop={event.get('lost_hop')}, p_loss={float(event.get('loss_probability', 0.0)):.2%}"
        lines.append(
            f"{event['copy']} [{event['path_role']}]: arrival={arrival_text}, "
            f"action={event['destination_action']}{lost_text}, path={format_path(event['path_nodes'])}"
        )
        for hop in event.get("hop_trace", []):
            status = "ok" if hop.get("delivered") else "lost"
            penalties = hop.get("diversity_penalties", [])
            penalty_text = f", penalties={penalties}" if penalties else ""
            lines.append(
                f"  hop {hop['from']}->{hop['to']}: connected={bool(hop.get('connected', True))}, "
                f"distance={float(hop.get('distance_m', 0.0)):.2f}m, "
                f"loss={float(hop['packet_loss']):.2%}, sample={float(hop['random_sample']):.4f}, "
                f"q={float(hop.get('raw_q_value', 0.0)):.3f}->{float(hop.get('q_value', 0.0)):.3f}, "
                f"{status}{penalty_text}"
            )

    lines.extend([
        "",
        "Meaning",
        "-" * 72,
        "The first arriving copy is accepted at the destination.",
        "Later copies with the same packet_id are recognized as duplicates and dropped.",
    ])

    with open(trace_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    json_path = os.path.join(output_dir, "frer_packet_trace.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "flow": flow.__dict__,
            "seed": seed,
            "decision": {
                "should_replicate": decision.should_replicate,
                "reason": decision.reason,
                "reliability_estimate": decision.reliability_estimate,
                "resource_cost_slots": decision.resource_cost_slots,
                "deadline_feasible": decision.deadline_feasible,
                "metadata": {
                    key: value for key, value in decision.metadata.items()
                    if key != "schedule"
                },
            },
            "simulation": {
                "packet_id": simulation.packet_id,
                "delivered": simulation.delivered,
                "accepted_packets": simulation.accepted_packets,
                "duplicate_packets": simulation.duplicate_packets,
                "lost_copies": simulation.lost_copies,
                "transmitted_copies": simulation.transmitted_copies,
                "first_arrival_time_ms": simulation.first_arrival_time_ms,
            },
            "events": events,
        }, f, ensure_ascii=False, indent=2)

    return trace_path


def plot_demo(output_dir: str, env, flow, decision, events: List[Dict[str, object]]) -> str:
    """绘制 FRER 单包过程图。

    图中：
        灰色点/线：当前拓扑节点和通信链路；
        蓝色线：Primary 路径；
        橙色线：Backup 路径；
        绿色方块：源节点；
        红色星形：目的节点；
        黄色菱形：局部复制触发点；
        红色虚线：不连通或无效传输段。
    """
    os.makedirs(output_dir, exist_ok=True)
    figure_path = os.path.join(output_dir, "frer_packet_process.png")

    positions = env.node_positions
    mode = decision.metadata.get("mode", "static_paths")
    event_by_copy = {event["copy"]: event for event in events}
    fig, ax = plt.subplots(figsize=(10, 8))

    # 先画所有节点作为背景。
    ax.scatter(positions[:, 0], positions[:, 1], s=28, c="#CBD5E1", edgecolors="#64748B", linewidths=0.4, zorder=2)
    for node_id, (x, y) in enumerate(positions):
        ax.text(x, y, str(node_id), fontsize=7, ha="center", va="center", color="#0F172A", zorder=3)

    if getattr(env, "_connectivity_mask", None) is None:
        env._refresh_topology_cache()
    # np.triu(..., k=1) 只取邻接矩阵上三角，避免同一条无向边画两次。
    edge_rows, edge_cols = np.where(np.triu(env._connectivity_mask, k=1))
    for u, v in zip(edge_rows.tolist(), edge_cols.tolist()):
        ax.plot(
            [positions[u, 0], positions[v, 0]],
            [positions[u, 1], positions[v, 1]],
            color="#CBD5E1",
            linewidth=0.6,
            alpha=0.28,
            zorder=1,
        )

    colors = ["#2563EB", "#EA580C", "#16A34A"]
    labels = ["Primary", "Backup", "Extra"]
    for idx, path in enumerate(decision.selected_paths):
        # enumerate 会同时给出 idx 和 path；idx 从 0 开始，用于选颜色和 Copy 编号。
        nodes = path_nodes(path)
        color = colors[min(idx, len(colors) - 1)]
        label = labels[min(idx, len(labels) - 1)]
        copy_event = event_by_copy.get(f"Copy{idx + 1}", {})
        if mode in {"dynamic_online", "local_risk_aware"}:
            hop_trace = copy_event.get("hop_trace", [])
            invalid_links = sum(1 for hop in hop_trace if not bool(hop.get("connected", False)))
        else:
            hop_trace = []
            invalid_links, _ = path_link_stats(env, nodes)
        legend_label = f"{label} ({max(len(nodes) - 1, 0)} hops"
        if invalid_links:
            legend_label += f", {invalid_links} invalid"
        legend_label += ")"
        if mode == "dynamic_online":
            # 源端动态复制模式：优先使用 hop_trace 中记录的动态坐标和连通状态。
            for hop_idx, hop in enumerate(hop_trace):
                from_pos = hop.get("from_pos", [positions[int(hop["from"]), 0], positions[int(hop["from"]), 1]])
                to_pos = hop.get("to_pos", [positions[int(hop["to"]), 0], positions[int(hop["to"]), 1]])
                connected = bool(hop.get("connected", False))
                ax.plot(
                    [float(from_pos[0]), float(to_pos[0])],
                    [float(from_pos[1]), float(to_pos[1])],
                    color=color if connected else "#DC2626",
                    linewidth=2.8 if connected else 2.2,
                    linestyle="-" if connected else "--",
                    marker="o",
                    markersize=4,
                    label=legend_label if hop_idx == 0 else None,
                    zorder=4,
                )
        else:
            # local 和 static 模式这里按最终 path_nodes 逐段画线。
            for hop_idx, (u, v) in enumerate(zip(nodes[:-1], nodes[1:])):
                connected = hop_is_connected(env, u, v)
                ax.plot(
                    [positions[u, 0], positions[v, 0]],
                    [positions[u, 1], positions[v, 1]],
                    color=color if connected else "#DC2626",
                    linewidth=2.8 if connected else 2.2,
                    linestyle="-" if connected else "--",
                    marker="o",
                    markersize=4,
                    label=legend_label if hop_idx == 0 else None,
                    zorder=4,
                )

    src = flow.source
    dst = flow.destination
    ax.scatter([positions[src, 0]], [positions[src, 1]], s=160, marker="s", c="#22C55E", edgecolors="black", linewidths=1.0, zorder=5)
    ax.scatter([positions[dst, 0]], [positions[dst, 1]], s=180, marker="*", c="#EF4444", edgecolors="black", linewidths=1.0, zorder=5)

    ax.annotate(
        "Copy at source",
        xy=(positions[src, 0], positions[src, 1]),
        xytext=(positions[src, 0] + env.area_size * 0.04, positions[src, 1] + env.area_size * 0.05),
        arrowprops={"arrowstyle": "->", "color": "#166534"},
        fontsize=10,
        color="#166534",
    )
    if decision.metadata.get("replication_triggered", False):
        # 只有 local 模式真正有“中途复制点”，源端复制则只标源节点。
        rep_node = int(decision.metadata.get("replication_node", src))
        rep_pos = decision.metadata.get("replication_position")
        if rep_pos is None:
            rep_x, rep_y = positions[rep_node, 0], positions[rep_node, 1]
        else:
            rep_x, rep_y = float(rep_pos[0]), float(rep_pos[1])
        ax.scatter(
            [rep_x],
            [rep_y],
            s=170,
            marker="D",
            c="#F59E0B",
            edgecolors="black",
            linewidths=1.0,
            zorder=6,
        )
        ax.annotate(
            "Local copy trigger",
            xy=(rep_x, rep_y),
            xytext=(rep_x + env.area_size * 0.035, rep_y + env.area_size * 0.04),
            arrowprops={"arrowstyle": "->", "color": "#92400E"},
            fontsize=10,
            color="#92400E",
        )
    ax.annotate(
        "Eliminate duplicates at destination",
        xy=(positions[dst, 0], positions[dst, 1]),
        xytext=(positions[dst, 0] - env.area_size * 0.28, positions[dst, 1] - env.area_size * 0.06),
        arrowprops={"arrowstyle": "->", "color": "#991B1B"},
        fontsize=10,
        color="#991B1B",
    )

    event_lines = []
    for item in events:
        if item.get("arrival_time_ms") is None:
            event_lines.append(f"{item['copy']}: LOST {item.get('lost_hop')}")
        else:
            event_lines.append(f"{item['copy']}: {item['destination_action']} @ {float(item['arrival_time_ms']):.1f}ms")
    event_text = "\n".join(event_lines)
    ax.text(
        0.02,
        0.02,
        event_text,
        transform=ax.transAxes,
        fontsize=10,
        va="bottom",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.92},
    )

    if mode == "local_risk_aware":
        title_prefix = "Local Risk-aware"
    elif mode == "dynamic_online":
        title_prefix = "Source-based Dynamic"
    else:
        title_prefix = "Static"
    ax.set_title(f"{title_prefix} FRER Packet Replication and Duplicate Elimination")
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_xlim(0, env.area_size)
    ax.set_ylim(0, env.area_size)
    ax.grid(True, alpha=0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return figure_path


def main():
    """demo 命令行入口。

    执行步骤：
        1. 找到实验目录和 checkpoint；
        2. 加载训练配置、环境和 TS-GNN agent；
        3. 根据 mode 选择 local/dynamic/static 演示逻辑；
        4. 写 trace 文本/JSON；
        5. 绘制过程图并打印关键路径。
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    configured_experiment_dir = DEMO_CONFIG.get("experiment_dir")
    default_experiment_dir = (
        configured_experiment_dir
        if configured_experiment_dir
        else find_latest_experiment(script_dir)
    )

    # argparse 让脚本既能直接改 DEMO_CONFIG，也能临时用命令行覆盖参数。
    parser = argparse.ArgumentParser(description="Demonstrate one FRER packet replication/elimination process.")
    parser.add_argument("--experiment-dir", type=str, default=default_experiment_dir)
    parser.add_argument("--checkpoint-name", type=str, default=DEMO_CONFIG["checkpoint_name"], choices=["best_model.pth", "final_model.pth"])
    parser.add_argument("--mode", type=str, default=DEMO_CONFIG["mode"], choices=["local", "dynamic", "static"],
                        help="local triggers risk-aware in-path replication; dynamic copies at source; static freezes topology.")
    parser.add_argument("--max-attempts", type=int, default=DEMO_CONFIG["max_attempts"])
    parser.add_argument("--risk-threshold", type=float, default=DEMO_CONFIG["risk_threshold"],
                        help="Risk score threshold for local replication.")
    parser.add_argument("--min-replication-hop", type=int, default=DEMO_CONFIG["min_replication_hop"],
                        help="Minimum hop index before local replication can trigger.")
    parser.add_argument("--max-backup-extra-hops", type=int, default=DEMO_CONFIG["max_backup_extra_hops"],
                        help="Optional backup branch detour limit. -1 disables the limit; otherwise backup_hops <= primary_hops + value.")
    parser.add_argument("--loop-policy", type=str, default=DEMO_CONFIG["loop_policy"], choices=["soft", "hard"],
                        help="Loop handling: hard gives clean simple paths for demos; soft matches the main evaluation.")
    parser.add_argument("--seed-offset", type=int, default=DEMO_CONFIG["seed_offset"],
                        help="Offset added to topology seeds, useful for drawing examples from a different topology batch.")
    parser.add_argument("--random-seed-offset", action="store_true", default=bool(DEMO_CONFIG["random_seed_offset"]),
                        help="Use a time-based seed offset so every run samples a different topology batch.")
    # 互斥参数组：随机丢包启用/禁用只能二选一。
    loss_group = parser.add_mutually_exclusive_group()
    loss_group.add_argument("--enable-random-loss", dest="random_loss_enabled", action="store_true",
                            help="Enable stochastic per-hop packet loss.")
    loss_group.add_argument("--disable-random-loss", dest="random_loss_enabled", action="store_false",
                            help="Disable per-hop random loss to demonstrate duplicate elimination deterministically.")
    parser.set_defaults(random_loss_enabled=bool(DEMO_CONFIG["random_loss_enabled"]))
    parser.add_argument("--output-dir", type=str, default=DEMO_CONFIG["output_dir"])
    args = parser.parse_args()

    if not args.experiment_dir or not os.path.isdir(args.experiment_dir):
        raise FileNotFoundError("No experiment directory found. Train a model first or pass --experiment-dir.")

    config_path = os.path.join(args.experiment_dir, "config.json")
    checkpoint_path = os.path.join(args.experiment_dir, "checkpoints", args.checkpoint_name)
    if not os.path.exists(checkpoint_path) and args.checkpoint_name == "final_model.pth":
        checkpoint_path = os.path.join(args.experiment_dir, "checkpoints", "best_model.pth")

    env_config, agent_config = load_config(config_path)
    env = EnhancedRoutingEnv(env_config)
    agent = TSGNNRouterAgent(agent_config)
    agent.load(checkpoint_path)

    if args.random_seed_offset:
        # 用当前时分秒做 seed_offset，可以每次运行都抽不同拓扑批次。
        args.seed_offset = int(datetime.now().strftime("%H%M%S"))

    enable_random_loss = bool(args.random_loss_enabled)
    max_backup_extra_hops = None if int(args.max_backup_extra_hops) < 0 else int(args.max_backup_extra_hops)
    if args.mode == "local":
        # 当前论文主线：局部风险感知复制。
        seed, flow, decision, simulation = find_local_frer_demo(
            env,
            agent,
            max_attempts=args.max_attempts,
            enable_random_loss=enable_random_loss,
            seed_offset=args.seed_offset,
            risk_threshold=args.risk_threshold,
            min_replication_hop=args.min_replication_hop,
            max_backup_extra_hops=max_backup_extra_hops,
            loop_policy=args.loop_policy,
        )
    elif args.mode == "dynamic":
        # 对比方案：源端一开始复制，两份副本都动态选路。
        seed, flow, decision, simulation = find_dynamic_frer_demo(
            env,
            agent,
            max_attempts=args.max_attempts,
            enable_random_loss=enable_random_loss,
            seed_offset=args.seed_offset,
            loop_policy=args.loop_policy,
        )
    else:
        # 旧版静态候选路径方案：先规划完整主/备路径，再模拟包级传输。
        router = MultiPathGNNRouter(beam_width=3, topk_paths=5, max_steps=env.max_steps)
        seed, flow, decision = find_replicated_decision(
            env,
            agent,
            router,
            max_attempts=args.max_attempts,
            enable_random_loss=enable_random_loss,
            seed_offset=args.seed_offset,
        )
        if not decision.should_replicate:
            print("No replicated decision found. Showing the last primary-only FRER decision instead.")
        simulation = simulate_elimination(env, decision, seed=int(seed or 0), enable_random_loss=enable_random_loss)

    if decision is None or simulation is None:
        raise RuntimeError("No FRER demo decision could be generated.")

    events = simulation.event_dicts()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(script_dir, "runs", "frer_packet_demo", timestamp)
    trace_path = write_trace(output_dir, env, flow, decision, simulation, seed, enable_random_loss=enable_random_loss)
    figure_path = plot_demo(output_dir, env, flow, decision, events)

    print("\nFRER packet process demo")
    print("=" * 72)
    print(f"Experiment: {args.experiment_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Mode: {args.mode}")
    print(f"Seed offset: {args.seed_offset} | chosen seed: {seed}")
    print(f"Loop policy: {args.loop_policy}")
    print(
        f"Risk threshold: {args.risk_threshold} | "
        f"Min replication hop: {args.min_replication_hop} | "
        f"Max backup extra hops: {args.max_backup_extra_hops}"
    )
    print(f"Flow {flow.flow_id}: {flow.source} -> {flow.destination}, type={flow.flow_type}, priority={flow.priority}")
    print(f"Replication point: node {decision.metadata.get('replication_node', flow.source)}")
    if decision.metadata.get("replication_triggered", False):
        print(
            f"Local trigger: hop={decision.metadata.get('replication_hop')} | "
            f"risk={float(decision.metadata.get('replication_risk', 0.0)):.4f}"
        )
    print(f"Elimination point: node {flow.destination}")
    print(f"Decision: should_replicate={decision.should_replicate}, reason={decision.reason}")
    print(f"Per-hop random loss: {enable_random_loss}")
    print(f"Packet delivered: {simulation.delivered} | lost copies: {simulation.lost_copies}/{simulation.transmitted_copies}")
    for event in events:
        arrival = event["arrival_time_ms"]
        arrival_text = "not arrived" if arrival is None else f"{float(arrival):.2f}ms"
        lost_text = f" | lost_hop={event.get('lost_hop')}" if event.get("lost") else ""
        print(
            f"{event['copy']} {event['path_role']}: {format_path(event['path_nodes'])} | "
            f"arrival={arrival_text} | {event['destination_action']}{lost_text}"
        )
    print(f"\nTrace saved to: {trace_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
