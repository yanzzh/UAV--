"""Batch evaluation for dynamic online FRER.

本文件是旧版逐副本聚合“批量实验统计”入口。
当前论文开发对照使用 run_frer_controls.py 的共享资源事件模型；
本文件结果不直接作为research_v4复制收益证据，审计见research/16_FRER_AUDIT.md。

它和 demo_frer_packet_process.py 的区别：
    - demo 会努力找一个好看的单包过程，用来展示复制/消重；
    - evaluate_dynamic_frer 会按多个 seed 批量跑，不挑例子，统计整体成功率。

输出内容：
    - dynamic_frer_results.csv：每个 seed 的详细结果；
    - dynamic_frer_summary.json：聚合指标；
    - dynamic_frer_summary.png：PDR、时延、路径差异、跳数等图。
"""

# 局部复制统计
# python UAV学习/evaluate_dynamic_frer.py --strategy local --num-runs 300 --seed-offset 0 --disable-random-loss

# 源端复制
# python UAV学习/evaluate_dynamic_frer.py --strategy source --num-runs 300 --seed-offset 0 --disable-random-loss

# 测试最小复制跳数限制 
# python UAV学习/evaluate_dynamic_frer.py --strategy local --num-runs 300 --risk-threshold 0.35 --min-replication-hop 1

# 测试backup绕路限制 
# python UAV学习/evaluate_dynamic_frer.py --strategy local --num-runs 300 --risk-threshold 0.35 --min-replication-hop 1 --max-backup-extra-hops 4
import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime
from statistics import mean
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from demo_frer_packet_process import build_demo_flow, find_latest_experiment, load_config
from stage2_frer.dynamic_frer_simulator import simulate_dynamic_frer, simulate_local_frer
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv
from stage2_frer.frer_manager import FRERManager
from stage1_routing.ts_gnn_router import TSGNNRouterAgent


# =========================
# Unified Evaluation Config
# =========================
# Edit this block for normal runs. Command-line arguments can still override
# these values when you want a one-off experiment.
EVALUATION_CONFIG = {
    # 统一配置区：日常实验优先改这里。
    # argparse 命令行参数仍然可以覆盖这里的默认值，适合临时跑一组参数。
    # None means: automatically use the latest ts_gnn_router_* experiment.
    "experiment_dir": None,
    "checkpoint_name": "final_model.pth",  # final_model.pth / best_model.pth

    # FRER strategy: "local" = local risk-aware copy; "source" = copy at source.
    "strategy": "local",
    "num_runs": 300,
    "seed_offset": 0,

    # Local FRER parameters.
    # "risk_threshold": 0.35,
    "risk_threshold": 0.45,
    "min_replication_hop": 1,
    # -1 disables the limit; otherwise backup_hops <= primary_hops + value.
    "max_backup_extra_hops": -1,
    # "soft" follows the first-stage training idea: revisit nodes are penalized.
    # "hard" forces simple paths and is better for clean visual demos.
    "loop_policy": "soft",

    # True = simulate stochastic per-hop packet loss.
    # False = only evaluate reachability/path selection without random packet loss.
    "random_loss_enabled": False,

    # None means: runs/dynamic_frer_eval/<timestamp>
    "output_dir": None,
}


def safe_mean(values: List[float]) -> float:
    """安全求平均值。

    statistics.mean([]) 会报错，所以空列表返回 0.0。
    """
    return float(mean(values)) if values else 0.0


def path_edges(nodes: List[int]) -> set:
    """把节点路径转成无向边集合，用于计算主备路径共享边。"""
    return {
        tuple(sorted((int(u), int(v))))
        for u, v in zip(nodes[:-1], nodes[1:])
    }


def path_intermediate_nodes(nodes: List[int]) -> set:
    """返回路径中间节点集合，忽略源节点和目的节点。"""
    if len(nodes) <= 2:
        return set()
    return set(nodes[1:-1])


def branch_after_replication(nodes: List[int], replication_hop) -> List[int]:
    """截取复制点之后的路径分支。

    局部 FRER 中，主副本和备用副本在复制点之前共享前缀。
    比较路径差异时，只比较复制点之后的分支更公平。
    replication_hop 可能来自 CSV/JSON，所以这里要兼容空字符串和非整数。
    """
    if replication_hop == "":
        return list(nodes)
    try:
        idx = int(replication_hop)
    except (TypeError, ValueError):
        return list(nodes)
    if idx < 0 or idx >= len(nodes):
        return list(nodes)
    return list(nodes[idx:])


def event_failure_reason(event) -> str:
    """把单个副本事件归类成失败原因。

    这用于回答“PDR 为什么没到 100%”：
        - RANDOM_PACKET_LOSS：随机丢包；
        - DISCONNECTED_LINK：链路不连通；
        - NO_NEIGHBOR/MAX_STEPS：动态选路失败；
        - DELIVERED：该副本成功。
    """
    if event is None:
        return "NO_COPY"
    if bool(event.delivered):
        return "DELIVERED"

    action = str(getattr(event, "destination_action", "") or "")
    if getattr(event, "lost_hop", None) is not None:
        hop_trace = list(getattr(event, "hop_trace", []) or [])
        last_hop = hop_trace[-1] if hop_trace else {}
        if last_hop and not bool(last_hop.get("connected", True)):
            return "DISCONNECTED_LINK"
        if action and action not in {"NOT_ARRIVED", "PENDING_ELIMINATION"}:
            return action
        return "RANDOM_PACKET_LOSS"

    if action:
        return action
    return "NOT_DELIVERED"


def packet_failure_reason(delivered: bool, primary_reason: str, backup_reason: str) -> str:
    """汇总一个 packet 的失败原因。

    如果主副本和备用副本失败原因不同，就组合成
    PRIMARY_xxx__BACKUP_yyy，便于统计。
    """
    if delivered:
        return "DELIVERED"
    if backup_reason == "NO_COPY":
        return primary_reason
    if primary_reason == backup_reason:
        return primary_reason
    return f"PRIMARY_{primary_reason}__BACKUP_{backup_reason}"


def evaluate_one_seed(env: EnhancedRoutingEnv,
                      agent: TSGNNRouterAgent,
                      seed: int,
                      enable_random_loss: bool,
                      strategy: str = "local",
                      risk_threshold: float = 0.35,
                      min_replication_hop: int = 1,
                      max_backup_extra_hops: Optional[int] = None,
                      loop_policy: str = "soft") -> Dict[str, float]:
    """运行一个随机种子下的一次 FRER 评估。

    seed 会影响：
        - 环境拓扑随机性；
        - 业务流编号；
        - 随机丢包采样。

    strategy:
        "local"  -> 局部风险触发复制，当前主线；
        "source" -> 源端一开始复制，用作对比。

    返回一个扁平 dict，方便直接写 CSV。
    """
    np.random.seed(seed)
    env.reset()
    flow = build_demo_flow(env, flow_id=seed + 1)
    if strategy == "source":
        decision, simulation, _ = simulate_dynamic_frer(
            env,
            agent,
            flow,
            seed=seed,
            enable_random_loss=enable_random_loss,
            loop_policy=loop_policy,
        )
    else:
        decision, simulation, _ = simulate_local_frer(
            env,
            agent,
            flow,
            seed=seed,
            enable_random_loss=enable_random_loss,
            risk_threshold=risk_threshold,
            min_replication_hop=min_replication_hop,
            max_backup_extra_hops=max_backup_extra_hops,
            loop_policy=loop_policy,
        )

    # 按 Copy1、Copy2 的编号排序，确保 primary/backup 的统计位置稳定。
    events_by_copy = sorted(
        simulation.events,
        key=lambda event: int(str(event.copy_name).replace("Copy", "") or 0),
    )
    primary = events_by_copy[0] if events_by_copy else None
    backup = events_by_copy[1] if len(events_by_copy) > 1 else None

    delivered_copies = sum(int(event.delivered) for event in events_by_copy)
    primary_nodes = primary.path_nodes if primary is not None else []
    backup_nodes = backup.path_nodes if backup is not None else []
    replication_hop = decision.metadata.get("replication_hop", 0 if strategy == "source" else "")
    compare_primary_nodes = primary_nodes
    compare_backup_nodes = backup_nodes
    if strategy == "local" and bool(decision.metadata.get("replication_triggered", False)):
        # 局部复制只比较复制点之后的分支路径，避免公共前缀把重叠率拉高。
        compare_primary_nodes = branch_after_replication(primary_nodes, replication_hop)
        compare_backup_nodes = branch_after_replication(backup_nodes, replication_hop)

    frer_manager = FRERManager()
    overlap = frer_manager.overlap_metrics(compare_primary_nodes, compare_backup_nodes) if compare_primary_nodes and compare_backup_nodes else {}
    primary_edges = path_edges(compare_primary_nodes)
    backup_edges = path_edges(compare_backup_nodes)
    primary_intermediate = path_intermediate_nodes(compare_primary_nodes)
    backup_intermediate = path_intermediate_nodes(compare_backup_nodes)

    first_arrival = simulation.first_arrival_time_ms
    on_time = bool(simulation.delivered and first_arrival is not None and first_arrival <= flow.deadline)
    both_arrived = delivered_copies >= 2
    duplicate_triggered = simulation.duplicate_packets > 0
    primary_reason = event_failure_reason(primary)
    backup_reason = event_failure_reason(backup)
    packet_reason = packet_failure_reason(bool(simulation.delivered), primary_reason, backup_reason)

    # 返回值中的 0/1 字段后续会用 mean 直接变成比例。
    return {
        "seed": int(seed),
        "delivered": int(simulation.delivered),
        "on_time": int(on_time),
        "both_copies_arrived": int(both_arrived),
        "duplicate_triggered": int(duplicate_triggered),
        "accepted_packets": int(simulation.accepted_packets),
        "duplicate_packets": int(simulation.duplicate_packets),
        "lost_copies": int(simulation.lost_copies),
        "transmitted_copies": int(simulation.transmitted_copies),
        "copy_failure_rate": float(simulation.copy_failure_rate),
        "strategy": strategy,
        "loop_policy": decision.metadata.get("loop_policy", loop_policy),
        "replication_triggered": int(bool(decision.metadata.get("replication_triggered", strategy == "source"))),
        "decision_reason": getattr(decision, "reason", ""),
        "replication_node": decision.metadata.get("replication_node", flow.source),
        "replication_hop": replication_hop,
        "replication_risk": decision.metadata.get("replication_risk", ""),
        "min_replication_hop": decision.metadata.get("min_replication_hop", min_replication_hop if strategy == "local" else ""),
        "max_backup_extra_hops": decision.metadata.get("max_backup_extra_hops", "" if max_backup_extra_hops is None else max_backup_extra_hops),
        "first_arrival_ms": "" if first_arrival is None else float(first_arrival),
        "deadline_ms": float(flow.deadline),
        "primary_delivered": int(primary.delivered) if primary is not None else 0,
        "backup_delivered": int(backup.delivered) if backup is not None else 0,
        "primary_destination_action": "" if primary is None else str(primary.destination_action),
        "backup_destination_action": "" if backup is None else str(backup.destination_action),
        "primary_failure_reason": primary_reason,
        "backup_failure_reason": backup_reason,
        "packet_failure_reason": packet_reason,
        "primary_hops": max(len(primary_nodes) - 1, 0),
        "backup_hops": max(len(backup_nodes) - 1, 0),
        "primary_delay_ms": float(primary.route_delay_ms) if primary is not None else 0.0,
        "backup_delay_ms": float(backup.route_delay_ms) if backup is not None else 0.0,
        "node_overlap": float(overlap.get("node_overlap", 0.0)),
        "edge_overlap": float(overlap.get("edge_overlap", 0.0)),
        "same_first_hop": int(bool(overlap.get("same_first_hop", 0.0))),
        "same_last_hop": int(bool(overlap.get("same_last_hop", 0.0))),
        "shared_edges": int(len(primary_edges & backup_edges)),
        "shared_intermediate_nodes": int(len(primary_intermediate & backup_intermediate)),
        "primary_path": "->".join(str(node) for node in primary_nodes),
        "backup_path": "->".join(str(node) for node in backup_nodes),
    }


def summarize(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """把所有 seed 的行结果聚合成论文指标。

    例如：
        pdr_delivery_rate = delivered 字段的平均值；
        duplicate_elimination_trigger_rate = duplicate_triggered 字段的平均值；
        average_edge_overlap = 主备分支边重叠率均值。
    """
    delivered_rows = [row for row in rows if int(row["delivered"]) == 1]
    arrival_values = [
        float(row["first_arrival_ms"])
        for row in delivered_rows
        if row["first_arrival_ms"] != ""
    ]
    triggered_rows = [row for row in rows if int(row.get("replication_triggered", 0)) == 1]
    trigger_hops = [
        float(row["replication_hop"])
        for row in triggered_rows
        if row.get("replication_hop", "") != ""
    ]
    packet_failure_rows = [row for row in rows if int(row["delivered"]) == 0]
    primary_failure_rows = [row for row in rows if row.get("primary_failure_reason") != "DELIVERED"]
    backup_failure_rows = [row for row in rows if row.get("backup_failure_reason") not in {"DELIVERED", "NO_COPY"}]

    def count_reasons(selected_rows: List[Dict[str, float]], key: str) -> Dict[str, int]:
        """统计某个失败原因字段中每类原因出现次数。"""
        return dict(Counter(str(row.get(key, "UNKNOWN")) for row in selected_rows))

    return {
        "num_runs": len(rows),
        "replication_trigger_rate": safe_mean([float(row.get("replication_triggered", 0)) for row in rows]),
        "pdr_delivery_rate": safe_mean([float(row["delivered"]) for row in rows]),
        "deadline_satisfaction_ratio": safe_mean([float(row["on_time"]) for row in rows]),
        "both_copies_arrived_rate": safe_mean([float(row["both_copies_arrived"]) for row in rows]),
        "duplicate_elimination_trigger_rate": safe_mean([float(row["duplicate_triggered"]) for row in rows]),
        "average_copy_failure_rate": safe_mean([float(row["copy_failure_rate"]) for row in rows]),
        "average_first_arrival_ms_delivered_only": safe_mean(arrival_values),
        "average_primary_hops": safe_mean([float(row["primary_hops"]) for row in rows]),
        "average_backup_hops": safe_mean([float(row["backup_hops"]) for row in rows]),
        "average_transmitted_copies": safe_mean([float(row["transmitted_copies"]) for row in rows]),
        "average_replication_hop": safe_mean(trigger_hops),
        "average_node_overlap": safe_mean([float(row["node_overlap"]) for row in rows]),
        "average_edge_overlap": safe_mean([float(row["edge_overlap"]) for row in rows]),
        "distinct_first_hop_rate": 1.0 - safe_mean([float(row["same_first_hop"]) for row in rows]),
        "distinct_last_hop_rate": 1.0 - safe_mean([float(row["same_last_hop"]) for row in rows]),
        "triggered_only_average_node_overlap": safe_mean([float(row["node_overlap"]) for row in triggered_rows]),
        "triggered_only_average_edge_overlap": safe_mean([float(row["edge_overlap"]) for row in triggered_rows]),
        "triggered_only_distinct_first_hop_rate": 1.0 - safe_mean([float(row["same_first_hop"]) for row in triggered_rows]) if triggered_rows else 0.0,
        "triggered_only_average_backup_hops": safe_mean([float(row["backup_hops"]) for row in triggered_rows]),
        "packet_failure_reason_counts": count_reasons(packet_failure_rows, "packet_failure_reason"),
        "primary_failure_reason_counts": count_reasons(primary_failure_rows, "primary_failure_reason"),
        "backup_failure_reason_counts": count_reasons(backup_failure_rows, "backup_failure_reason"),
    }


def write_csv(path: str, rows: List[Dict[str, float]]) -> None:
    """把逐 seed 结果写入 CSV。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(output_dir: str, rows: List[Dict[str, float]], summary: Dict[str, float]) -> str:
    """绘制批量评估总览图。

    四个子图分别表示：
        1. 投递/按时/复制/消重等比例；
        2. 首达时延分布；
        3. 主备路径节点重叠与边重叠；
        4. 主路径和备用路径跳数分布。
    """
    figure_path = os.path.join(output_dir, "dynamic_frer_summary.png")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    rate_names = [
        "Trigger",
        "PDR",
        "On-time",
        "Both copies",
        "Duplicate",
        "Distinct first",
    ]
    rate_values = [
        summary["replication_trigger_rate"],
        summary["pdr_delivery_rate"],
        summary["deadline_satisfaction_ratio"],
        summary["both_copies_arrived_rate"],
        summary["duplicate_elimination_trigger_rate"],
        summary["distinct_first_hop_rate"],
    ]
    axes[0, 0].bar(rate_names, rate_values, color=["#F59E0B", "#2563EB", "#16A34A", "#EA580C", "#7C3AED", "#0F766E"])
    axes[0, 0].set_ylim(0, 1.05)
    axes[0, 0].set_ylabel("Ratio")
    axes[0, 0].set_title("Delivery and FRER Rates")
    axes[0, 0].tick_params(axis="x", rotation=25)

    arrivals = [
        float(row["first_arrival_ms"])
        for row in rows
        if row["first_arrival_ms"] != ""
    ]
    if arrivals:
        # hist 是直方图，适合展示首达时延集中在哪个区间。
        axes[0, 1].hist(arrivals, bins=min(20, max(5, len(arrivals) // 5)), color="#2563EB", alpha=0.8)
    axes[0, 1].set_title("First Arrival Delay")
    axes[0, 1].set_xlabel("Delay (ms)")
    axes[0, 1].set_ylabel("Count")

    axes[1, 0].scatter(
        [float(row["node_overlap"]) for row in rows],
        [float(row["edge_overlap"]) for row in rows],
        c=["#16A34A" if int(row["delivered"]) else "#DC2626" for row in rows],
        alpha=0.75,
    )
    axes[1, 0].set_xlabel("Node overlap")
    axes[1, 0].set_ylabel("Edge overlap")
    axes[1, 0].set_title("Path Diversity")
    axes[1, 0].set_xlim(-0.02, 1.02)
    axes[1, 0].set_ylim(-0.02, 1.02)

    hop_data = [
        [float(row["primary_hops"]) for row in rows],
        [float(row["backup_hops"]) for row in rows],
    ]
    try:
        # 新版 matplotlib 使用 tick_labels；旧版使用 labels，这里兼容两种版本。
        axes[1, 1].boxplot(hop_data, tick_labels=["Primary", "Backup"])
    except TypeError:
        axes[1, 1].boxplot(hop_data, labels=["Primary", "Backup"])
    axes[1, 1].set_ylabel("Hops")
    axes[1, 1].set_title("Path Hop Count")

    fig.tight_layout()
    fig.savefig(figure_path, dpi=300)
    plt.close(fig)
    return figure_path


def print_summary(summary: Dict[str, float]) -> None:
    """把 summary 指标打印到终端。"""
    def print_reason_counts(title: str, counts: Dict[str, int]) -> None:
        """打印失败原因 Top 列表。"""
        if not counts:
            return
        total = max(sum(int(value) for value in counts.values()), 1)
        print(title)
        for reason, count in sorted(counts.items(), key=lambda item: int(item[1]), reverse=True)[:6]:
            print(f"  {reason}: {int(count)} ({int(count) / total:.2%})")

    print("\nDynamic FRER batch evaluation")
    print("=" * 72)
    print(f"Runs: {summary['num_runs']}")
    print(f"Replication trigger rate: {summary['replication_trigger_rate']:.2%}")
    print(f"PDR / delivery rate: {summary['pdr_delivery_rate']:.2%}")
    print(f"Deadline satisfaction ratio: {summary['deadline_satisfaction_ratio']:.2%}")
    print(f"Both copies arrived rate: {summary['both_copies_arrived_rate']:.2%}")
    print(f"Duplicate elimination trigger rate: {summary['duplicate_elimination_trigger_rate']:.2%}")
    print(f"Average copy failure rate: {summary['average_copy_failure_rate']:.2%}")
    print(f"Average first arrival delay: {summary['average_first_arrival_ms_delivered_only']:.2f} ms")
    print(f"Average transmitted copies: {summary['average_transmitted_copies']:.2f}")
    print(f"Average replication hop: {summary['average_replication_hop']:.2f}")
    print(f"Average node overlap: {summary['average_node_overlap']:.2%}")
    print(f"Average edge overlap: {summary['average_edge_overlap']:.2%}")
    print(f"Distinct first-hop rate: {summary['distinct_first_hop_rate']:.2%}")
    print(f"Triggered-only edge overlap: {summary['triggered_only_average_edge_overlap']:.2%}")
    print(f"Triggered-only distinct first-hop rate: {summary['triggered_only_distinct_first_hop_rate']:.2%}")
    print_reason_counts("Packet failure reasons:", summary.get("packet_failure_reason_counts", {}))
    print_reason_counts("Primary copy failure reasons:", summary.get("primary_failure_reason_counts", {}))
    print_reason_counts("Backup copy failure reasons:", summary.get("backup_failure_reason_counts", {}))


def main():
    """命令行入口。

    执行步骤：
        1. 读取统一配置和命令行参数；
        2. 找到实验目录和模型 checkpoint；
        3. 创建环境与 agent，加载 final_model/best_model；
        4. 循环多个 seed 调用 evaluate_one_seed；
        5. 写 CSV/JSON/PNG，并打印 summary。
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    configured_experiment_dir = EVALUATION_CONFIG.get("experiment_dir")
    default_experiment_dir = (
        configured_experiment_dir
        if configured_experiment_dir
        else find_latest_experiment(script_dir)
    )

    # argparse 用来支持命令行参数；default 来自 EVALUATION_CONFIG。
    parser = argparse.ArgumentParser(description="Batch evaluation for dynamic online FRER.")
    parser.add_argument("--experiment-dir", type=str, default=default_experiment_dir)
    parser.add_argument("--checkpoint-name", type=str, default=EVALUATION_CONFIG["checkpoint_name"], choices=["best_model.pth", "final_model.pth"])
    parser.add_argument("--strategy", type=str, default=EVALUATION_CONFIG["strategy"], choices=["local", "source"],
                        help="local triggers risk-aware in-path replication; source copies at the source.")
    parser.add_argument("--num-runs", type=int, default=EVALUATION_CONFIG["num_runs"])
    parser.add_argument("--seed-offset", type=int, default=EVALUATION_CONFIG["seed_offset"])
    parser.add_argument("--risk-threshold", type=float, default=EVALUATION_CONFIG["risk_threshold"],
                        help="Risk score threshold used by the local strategy.")
    parser.add_argument("--min-replication-hop", type=int, default=EVALUATION_CONFIG["min_replication_hop"],
                        help="Minimum hop index before local replication can trigger.")
    parser.add_argument("--max-backup-extra-hops", type=int, default=EVALUATION_CONFIG["max_backup_extra_hops"],
                        help="Optional backup branch detour limit. -1 disables the limit; otherwise backup_hops <= primary_hops + value.")
    parser.add_argument("--loop-policy", type=str, default=EVALUATION_CONFIG["loop_policy"], choices=["soft", "hard"],
                        help="Loop handling: soft penalizes revisits like training; hard enforces simple paths.")
    # 互斥参数组：--enable-random-loss 和 --disable-random-loss 不能同时出现。
    loss_group = parser.add_mutually_exclusive_group()
    loss_group.add_argument("--enable-random-loss", dest="random_loss_enabled", action="store_true",
                            help="Enable stochastic per-hop packet loss.")
    loss_group.add_argument("--disable-random-loss", dest="random_loss_enabled", action="store_false",
                            help="Disable packet loss to evaluate routing reachability without stochastic channel loss.")
    parser.set_defaults(random_loss_enabled=bool(EVALUATION_CONFIG["random_loss_enabled"]))
    parser.add_argument("--output-dir", type=str, default=EVALUATION_CONFIG["output_dir"])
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

    print("\nDynamic FRER evaluation config")
    print("=" * 72)
    print(f"Experiment: {args.experiment_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Strategy: {args.strategy}")
    print(f"Runs: {args.num_runs} | Seed offset: {args.seed_offset}")
    print(
        f"Risk threshold: {args.risk_threshold} | "
        f"Min replication hop: {args.min_replication_hop} | "
        f"Max backup extra hops: {args.max_backup_extra_hops}"
    )
    print(f"Loop policy: {args.loop_policy}")
    print(f"Random loss: {'enabled' if args.random_loss_enabled else 'disabled'}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(script_dir, "runs", "dynamic_frer_eval", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    rows: List[Dict[str, float]] = []
    enable_random_loss = bool(args.random_loss_enabled)
    max_backup_extra_hops = None if int(args.max_backup_extra_hops) < 0 else int(args.max_backup_extra_hops)
    for run_idx in range(max(1, int(args.num_runs))):
        # seed_offset 允许跳过前一批 seed，方便续跑或做不同拓扑区间测试。
        seed = int(args.seed_offset) + run_idx
        row = evaluate_one_seed(
            env,
            agent,
            seed=seed,
            enable_random_loss=enable_random_loss,
            strategy=args.strategy,
            risk_threshold=args.risk_threshold,
            min_replication_hop=args.min_replication_hop,
            max_backup_extra_hops=max_backup_extra_hops,
            loop_policy=args.loop_policy,
        )
        rows.append(row)
        if (run_idx + 1) % 10 == 0 or run_idx + 1 == args.num_runs:
            print(f"Finished {run_idx + 1}/{args.num_runs} runs")

    summary = summarize(rows)
    summary.update({
        "experiment_dir": args.experiment_dir,
        "checkpoint_path": checkpoint_path,
        "seed_offset": int(args.seed_offset),
        "strategy": args.strategy,
        "risk_threshold": float(args.risk_threshold),
        "min_replication_hop": int(args.min_replication_hop),
        "max_backup_extra_hops": "" if max_backup_extra_hops is None else int(max_backup_extra_hops),
        "loop_policy": args.loop_policy,
        "random_loss_enabled": bool(enable_random_loss),
    })

    csv_path = os.path.join(output_dir, "dynamic_frer_results.csv")
    summary_path = os.path.join(output_dir, "dynamic_frer_summary.json")
    write_csv(csv_path, rows)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    figure_path = plot_summary(output_dir, rows, summary)

    print_summary(summary)
    print(f"\nCSV saved to: {csv_path}")
    print(f"Summary saved to: {summary_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
