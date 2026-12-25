"""
第二部分：FRER 复制消除与优先级时隙调度独立对比实验。

这是旧版逐副本聚合/简化时隙对照。当前共享资源开发对照入口为
run_frer_controls.py，不能混用两套后端的可靠性结论；见research/16_FRER_AUDIT.md。

这个脚本只服务论文/中期报告中的“第二部分：业务流 + FRER + 时隙调度”。
它不修改 compare_gnn_experiments.py，也不和第一部分算法对比混在一起。

五个方案：
    Scheme 1: 单路径无调度
    Scheme 2: 单路径优先级调度
    Scheme 3: 源端 FRER
    Scheme 4: 局部风险 FRER
    Scheme 5: 局部风险 FRER + 优先级时隙调度

输出图：
    1. 不同业务流数量下 deadline 满足率对比；
    2. 不同业务流数量下平均端到端时延对比；
    3. 不同风险阈值下 Local-Risk-FRER 的复制触发率和 PDR；
    4. 不同方案资源利用率与平均时隙开销对比。
"""

import argparse
import csv
import json
import os
from dataclasses import replace
from datetime import datetime
from random import Random
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

from stage2_frer.dynamic_frer_simulator import simulate_dynamic_copy, simulate_dynamic_frer, simulate_local_frer
from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from common.flow import Flow, generate_flows
from stage2_frer.scheduler import SlotScheduler
from stage1_routing.ts_gnn_router import TSGNNRouterAgent


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


STAGE2_CONFIG = {
    # None 表示自动使用 experiments 下最新的 ts_gnn_router_* 实验。
    "experiment_dir": None,
    "checkpoint_name": "final_model.pth",

    # 中期调试可用 20~50，正式结果建议 100 或更高。
    "num_episodes": 50,

    # 第二部分推荐的两个 sweep。
    "flow_counts": [5, 10, 15, 20, 25],
    "risk_thresholds": [0.35, 0.45, 0.55, 0.65],

    # 默认参数。
    "default_flow_count": 10,
    "default_risk_threshold": 0.45,
    "num_slots": 10,
    "slot_duration_ms": 1.0,
    "slot_capacity_bits": 12000,
    "guard_slots": 0,

    # 第二部分要验证 FRER 的可靠性收益，默认开启随机链路丢包更容易体现主备副本价值。
    "random_loss_enabled": True,
    # 第二部分会把调度等待也计入端到端时延；适当放宽 deadline，避免所有方案都被过紧 deadline 压死。
    "deadline_scale": 4.0,
    "loop_policy": "soft",

    # None 表示 runs/stage2_frer_scheduling/<timestamp>
    "output_dir": None,
    "figure_dpi": 300,
}


FLOW_TYPES = ("control", "telemetry", "video")


SCHEMES = {
    "S1_SINGLE_NO_SCHED": {
        "label": "Single-Path",
        "color": "#4D4D4D",
        "marker": "o",
    },
    "S2_SINGLE_PRIORITY_SCHED": {
        "label": "Single+Sched",
        "color": "#377EB8",
        "marker": "+",
    },
    "S3_SOURCE_FRER": {
        "label": "Source-FRER",
        "color": "#FFB000",
        "marker": "x",
    },
    "S4_LOCAL_FRER": {
        "label": "Local-FRER",
        "color": "#4DAF4A",
        "marker": "s",
    },
    "S5_LOCAL_FRER_PRIORITY_SCHED": {
        "label": "Local-FRER+Sched",
        "color": "#E41A1C",
        "marker": "o",
    },
}


def find_latest_experiment(script_dir: str, prefix: str = "ts_gnn_router_") -> Optional[str]:
    """查找最新训练实验目录。"""
    experiments_dir = os.path.join(script_dir, "experiments")
    if not os.path.isdir(experiments_dir):
        return None
    candidates = [
        os.path.join(experiments_dir, name)
        for name in os.listdir(experiments_dir)
        if name.startswith(prefix) and os.path.isdir(os.path.join(experiments_dir, name))
    ]
    return sorted(candidates)[-1] if candidates else None


def load_config(config_path: str) -> Tuple[Dict, Dict]:
    """读取训练保存的 config.json。"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    env_config = dict(config["env_config"])
    if isinstance(env_config.get("service_class"), str):
        env_config["service_class"] = ServiceClass[env_config["service_class"]]
    agent_config = dict(config.get("agent_config", {}))
    return env_config, agent_config


def make_scheduler(num_slots: int) -> SlotScheduler:
    """按当前配置创建时隙调度器。"""
    return SlotScheduler(
        num_slots=int(num_slots),
        slot_duration_ms=float(STAGE2_CONFIG["slot_duration_ms"]),
        slot_capacity_bits=int(STAGE2_CONFIG["slot_capacity_bits"]),
        guard_slots=int(STAGE2_CONFIG["guard_slots"]),
    )


def flow_sort_key(flow: Flow) -> Tuple[float, int, float]:
    """优先级调度排序键：priority_score 高、priority 高、deadline 短的业务优先。"""
    return (float(flow.priority_score), int(flow.priority), -float(flow.deadline))


def scale_flow_deadlines(flows: List[Flow], deadline_scale: float) -> List[Flow]:
    """按实验场景放宽或收紧 deadline。

    第一阶段只评估路由时延，第二阶段会把 FRER 副本开销和时隙等待时延也计入端到端时延。
    因此这里单独给第二部分实验提供 deadline_scale，避免修改 flow.py 的基础业务流定义。
    """
    scale = max(float(deadline_scale), 1e-6)
    return [replace(flow, deadline=float(flow.deadline) * scale) for flow in flows]


def run_single_path(env: EnhancedRoutingEnv,
                    agent: TSGNNRouterAgent,
                    flow: Flow,
                    seed: int,
                    enable_random_loss: bool,
                    loop_policy: str) -> Dict[str, object]:
    """单路径 TS-GNN 动态路由，不做 FRER。"""
    env.source = int(flow.source)
    env.destination = int(flow.destination)
    env.current_node = int(flow.source)
    env.deadline = float(flow.deadline)
    env.config["deadline"] = float(flow.deadline)
    env.visited = {int(flow.source)}
    env.visited_times = {int(flow.source): 0}
    env.accumulated_delay = 0.0
    env.hop_count = 0
    env.step_count = 0
    env._invalidate_topology_cache()
    env._refresh_topology_cache()

    event = simulate_dynamic_copy(
        env=env,
        agent=agent,
        flow=flow,
        copy_index=1,
        packet_id=f"single-flow-{flow.flow_id}-packet-1",
        rng=Random(seed),
        enable_random_loss=enable_random_loss,
        loop_policy=loop_policy,
    )

    delivered = bool(event.delivered)
    first_arrival = event.arrival_time_ms
    on_time = bool(delivered and first_arrival is not None and first_arrival <= float(flow.deadline))
    return {
        "delivered": delivered,
        "on_time": on_time,
        "route_delay": float(event.route_delay_ms),
        "first_arrival": first_arrival,
        "path_nodes": list(event.path_nodes),
        "hops": max(len(event.path_nodes) - 1, 0),
        "slot_count": len(event.slots),
    }


def add_common_prefix_metrics(metrics: Dict[str, float],
                              flow: Flow,
                              delivered: bool,
                              on_time: bool,
                              route_delay: float,
                              total_delay: float) -> None:
    """累计通用指标。"""
    metrics["packets"] += 1
    metrics["delivered"] += int(delivered)
    metrics["on_time"] += int(on_time)
    metrics["route_delay_sum"] += float(route_delay)
    metrics["total_delay_sum"] += float(total_delay)
    flow_type = str(getattr(flow, "flow_type", "unknown"))
    if flow_type in FLOW_TYPES:
        metrics[f"{flow_type}_packets"] += 1
        metrics[f"{flow_type}_delivered"] += int(delivered)
        metrics[f"{flow_type}_on_time"] += int(on_time)


def empty_metrics() -> Dict[str, float]:
    """创建一组方案指标累加器。"""
    metrics = {
        "packets": 0.0,
        "delivered": 0.0,
        "on_time": 0.0,
        "route_delay_sum": 0.0,
        "total_delay_sum": 0.0,
        "waiting_delay_sum": 0.0,
        "resource_utilization_sum": 0.0,
        "resource_utilization_count": 0.0,
        "replicated": 0.0,
        "triggered": 0.0,
        "trigger_hop_sum": 0.0,
        "trigger_hop_count": 0.0,
        "reliability_sum": 0.0,
        "slot_cost_sum": 0.0,
        "duplicate_packets": 0.0,
        "redundant_budget": 0.0,
        "copy_count_sum": 0.0,
        "node_overlap_sum": 0.0,
        "edge_overlap_sum": 0.0,
        "overlap_count": 0.0,
    }
    for flow_type in FLOW_TYPES:
        metrics[f"{flow_type}_packets"] = 0.0
        metrics[f"{flow_type}_delivered"] = 0.0
        metrics[f"{flow_type}_on_time"] = 0.0
    return metrics


def finalize_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    """把累加器转成最终比例/均值。"""
    packets = max(metrics["packets"], 1.0)
    final_metrics = {
        "packet_delivery_ratio": metrics["delivered"] / packets,
        "deadline_satisfaction_ratio": metrics["on_time"] / packets,
        "avg_route_delay": metrics["route_delay_sum"] / packets,
        "avg_total_delay": metrics["total_delay_sum"] / packets,
        "avg_waiting_delay": metrics["waiting_delay_sum"] / packets,
        "resource_utilization": (
            metrics["resource_utilization_sum"] / max(metrics["resource_utilization_count"], 1.0)
        ),
        "replication_rate": metrics["replicated"] / packets,
        "trigger_rate": metrics["triggered"] / packets,
        "avg_replication_hop": metrics["trigger_hop_sum"] / max(metrics["trigger_hop_count"], 1.0),
        "avg_reliability": metrics["reliability_sum"] / packets,
        "avg_slot_cost": metrics["slot_cost_sum"] / packets,
        "duplicate_elimination_rate": metrics["duplicate_packets"] / max(metrics["redundant_budget"], 1.0),
        "avg_transmitted_copies": metrics["copy_count_sum"] / packets,
        "avg_node_overlap": metrics["node_overlap_sum"] / max(metrics["overlap_count"], 1.0),
        "avg_edge_overlap": metrics["edge_overlap_sum"] / max(metrics["overlap_count"], 1.0),
    }
    for flow_type in FLOW_TYPES:
        type_packets = max(metrics[f"{flow_type}_packets"], 1.0)
        final_metrics[f"{flow_type}_packet_delivery_ratio"] = metrics[f"{flow_type}_delivered"] / type_packets
        final_metrics[f"{flow_type}_deadline_satisfaction_ratio"] = metrics[f"{flow_type}_on_time"] / type_packets
    return final_metrics


def update_overlap_metrics(metrics: Dict[str, float], decision) -> None:
    """从 decision.metadata 中提取主备路径重叠率。"""
    overlap_items = list(getattr(decision, "metadata", {}).get("selected_overlap_metrics", []) or [])
    for item in overlap_items[1:]:
        metrics["node_overlap_sum"] += float(item.get("node_overlap", 0.0))
        metrics["edge_overlap_sum"] += float(item.get("edge_overlap", 0.0))
        metrics["overlap_count"] += 1


def evaluate_scheme(env: EnhancedRoutingEnv,
                    agent: TSGNNRouterAgent,
                    flows: List[Flow],
                    episode_snapshot: Dict,
                    scheme_name: str,
                    episode_seed: int,
                    risk_threshold: float,
                    scheduler: SlotScheduler,
                    enable_random_loss: bool,
                    loop_policy: str,
                    return_raw: bool = False) -> Dict[str, float]:
    """在同一拓扑快照和同一组业务流上评估一个方案。"""
    metrics = empty_metrics()
    route_delays: Dict[int, float] = {}
    queue_delays: Dict[int, float] = {flow.flow_id: 0.0 for flow in flows}
    delivered_by_flow: Dict[int, bool] = {}
    first_arrival_by_flow: Dict[int, Optional[float]] = {}
    route_delay_by_flow: Dict[int, float] = {}

    # 先得到每条流的路由/FRER结果。
    for flow in flows:
        env.load_snapshot(episode_snapshot)
        if scheme_name in {"S1_SINGLE_NO_SCHED", "S2_SINGLE_PRIORITY_SCHED"}:
            single = run_single_path(
                env,
                agent,
                flow,
                seed=episode_seed * 1000 + flow.flow_id,
                enable_random_loss=enable_random_loss,
                loop_policy=loop_policy,
            )
            delivered = bool(single["delivered"])
            first_arrival = single["first_arrival"]
            route_delay = float(single["route_delay"])
            route_delays[flow.flow_id] = route_delay
            delivered_by_flow[flow.flow_id] = delivered
            first_arrival_by_flow[flow.flow_id] = first_arrival
            route_delay_by_flow[flow.flow_id] = route_delay
            metrics["reliability_sum"] += 1.0 if delivered else 0.0
            metrics["slot_cost_sum"] += float(single.get("slot_count", max(len(single["path_nodes"]) - 1, 0)))
            metrics["copy_count_sum"] += 1.0
            if scheme_name == "S1_SINGLE_NO_SCHED":
                on_time = bool(delivered and first_arrival is not None and first_arrival <= float(flow.deadline))
                add_common_prefix_metrics(metrics, flow, delivered, on_time, route_delay, first_arrival or route_delay)
            continue

        # FRER only protects time-sensitive traffic. Video flows use a single copy to avoid wasting
        # redundant slots on bandwidth-oriented traffic.
        if str(getattr(flow, "flow_type", "")) not in {"control", "telemetry"}:
            single = run_single_path(
                env,
                agent,
                flow,
                seed=episode_seed * 1000 + flow.flow_id,
                enable_random_loss=enable_random_loss,
                loop_policy=loop_policy,
            )
            delivered = bool(single["delivered"])
            first_arrival = single["first_arrival"]
            route_delay = float(single["route_delay"])
            route_delays[flow.flow_id] = route_delay
            delivered_by_flow[flow.flow_id] = delivered
            first_arrival_by_flow[flow.flow_id] = first_arrival
            route_delay_by_flow[flow.flow_id] = route_delay
            metrics["reliability_sum"] += 1.0 if delivered else 0.0
            metrics["slot_cost_sum"] += float(single.get("slot_count", max(len(single["path_nodes"]) - 1, 0)))
            metrics["copy_count_sum"] += 1.0
            if scheme_name in {"S3_SOURCE_FRER", "S4_LOCAL_FRER"}:
                on_time = bool(delivered and first_arrival is not None and first_arrival <= float(flow.deadline))
                add_common_prefix_metrics(metrics, flow, delivered, on_time, route_delay, first_arrival or route_delay)
            continue

        if scheme_name == "S3_SOURCE_FRER":
            decision, simulation, _ = simulate_dynamic_frer(
                env,
                agent,
                flow,
                seed=episode_seed * 1000 + flow.flow_id,
                enable_random_loss=enable_random_loss,
                loop_policy=loop_policy,
            )
        else:
            decision, simulation, _ = simulate_local_frer(
                env,
                agent,
                flow,
                seed=episode_seed * 1000 + flow.flow_id,
                enable_random_loss=enable_random_loss,
                risk_threshold=risk_threshold,
                min_replication_hop=1,
                max_backup_extra_hops=2,
                loop_policy=loop_policy,
            )

        delivered = bool(simulation.delivered)
        first_arrival = simulation.first_arrival_time_ms
        route_delay = (
            float(decision.primary_path.total_delay)
            if getattr(decision, "primary_path", None) is not None
            else float(flow.deadline)
        )
        route_delays[flow.flow_id] = route_delay
        delivered_by_flow[flow.flow_id] = delivered
        first_arrival_by_flow[flow.flow_id] = first_arrival
        route_delay_by_flow[flow.flow_id] = route_delay

        triggered = bool(getattr(decision, "metadata", {}).get(
            "replication_triggered",
            scheme_name == "S3_SOURCE_FRER",
        ))
        metrics["replicated"] += int(bool(decision.should_replicate))
        metrics["triggered"] += int(triggered)
        if triggered and getattr(decision, "metadata", {}).get("replication_hop", "") != "":
            metrics["trigger_hop_sum"] += float(decision.metadata.get("replication_hop", 0.0))
            metrics["trigger_hop_count"] += 1
        metrics["reliability_sum"] += float(decision.reliability_estimate)
        metrics["slot_cost_sum"] += float(decision.resource_cost_slots)
        metrics["duplicate_packets"] += float(simulation.duplicate_packets)
        metrics["redundant_budget"] += float(simulation.redundant_copy_budget)
        metrics["copy_count_sum"] += float(simulation.transmitted_copies)
        update_overlap_metrics(metrics, decision)

        if scheme_name in {"S3_SOURCE_FRER", "S4_LOCAL_FRER"}:
            on_time = bool(delivered and first_arrival is not None and first_arrival <= float(flow.deadline))
            total_delay = float(first_arrival) if first_arrival is not None else float(flow.deadline)
            add_common_prefix_metrics(metrics, flow, delivered, on_time, route_delay, total_delay)

    # 方案 2 和方案 5 使用优先级时隙调度修正端到端总时延。
    if scheme_name in {"S2_SINGLE_PRIORITY_SCHED", "S5_LOCAL_FRER_PRIORITY_SCHED"}:
        scheduled_results, schedule_metrics = scheduler.schedule_flows(
            flows,
            route_delays=route_delays,
            queue_delays=queue_delays,
        )
        metrics["resource_utilization_sum"] += float(schedule_metrics["resource_utilization"])
        metrics["resource_utilization_count"] += 1.0
        for item in scheduled_results:
            flow_id = item.flow.flow_id
            delivered = bool(delivered_by_flow.get(flow_id, False))
            route_delay = float(route_delay_by_flow.get(flow_id, item.route_delay))
            base_arrival = first_arrival_by_flow.get(flow_id)
            if base_arrival is None:
                total_delay = float(item.total_delay)
            else:
                total_delay = float(base_arrival) + float(item.slot_waiting_delay) + float(item.queue_delay)
            on_time = bool(delivered and total_delay <= float(item.flow.deadline))
            metrics["waiting_delay_sum"] += float(item.slot_waiting_delay)
            add_common_prefix_metrics(metrics, item.flow, delivered, on_time, route_delay, total_delay)

    return metrics if return_raw else finalize_metrics(metrics)


def evaluate_all_schemes(env_config: Dict,
                         agent_config: Dict,
                         checkpoint_path: str,
                         num_episodes: int,
                         flow_count: int,
                         risk_threshold: float,
                         num_slots: int,
                         deadline_scale: float,
                         enable_random_loss: bool,
                         loop_policy: str,
                         seed_offset: int = 0) -> Dict[str, Dict[str, float]]:
    """评估五个方案。"""
    env = EnhancedRoutingEnv(env_config)
    agent = TSGNNRouterAgent(agent_config)
    agent.load(checkpoint_path)
    scheduler = make_scheduler(num_slots)

    accum = {scheme: empty_metrics() for scheme in SCHEMES.keys()}

    for episode in range(max(1, int(num_episodes))):
        seed = int(seed_offset) + episode
        np.random.seed(seed)
        env.reset()
        episode_snapshot = env.get_snapshot()
        flows = generate_flows(
            num_flows=int(flow_count),
            num_nodes=env.num_nodes,
            source=env.source,
            destination=env.destination,
            seed=seed,
        )
        flows = scale_flow_deadlines(flows, deadline_scale)

        for scheme_name in SCHEMES.keys():
            stats = evaluate_scheme(
                env=env,
                agent=agent,
                flows=flows,
                episode_snapshot=episode_snapshot,
                scheme_name=scheme_name,
                episode_seed=seed,
                risk_threshold=risk_threshold,
                scheduler=scheduler,
                enable_random_loss=enable_random_loss,
                loop_policy=loop_policy,
                return_raw=True,
            )
            for key, value in stats.items():
                accum[scheme_name][key] = accum[scheme_name].get(key, 0.0) + float(value)

    results: Dict[str, Dict[str, float]] = {}
    for scheme_name, values in accum.items():
        results[scheme_name] = finalize_metrics(values)
    return results


def plot_line_chart(path: str,
                    x_values: List[float],
                    series: Dict[str, List[float]],
                    title: str,
                    xlabel: str,
                    ylabel: str,
                    ylim: Optional[Tuple[float, float]] = None) -> None:
    """绘制统一折线图，风格与第一部分脚本保持一致。"""
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    for scheme_name, y_values in series.items():
        style = SCHEMES.get(scheme_name, {})
        ax.plot(
            x_values,
            y_values,
            label=style.get("label", scheme_name),
            color=style.get("color", None),
            marker=style.get("marker", "o"),
            linewidth=1.5,
            markersize=5,
            markerfacecolor="none" if style.get("marker") == "o" else None,
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=int(STAGE2_CONFIG["figure_dpi"]), bbox_inches="tight")
    plt.close(fig)


def plot_bar_chart(path: str,
                   values: Dict[str, float],
                   title: str,
                   ylabel: str,
                   scheme_names: Optional[List[str]] = None) -> None:
    """绘制柱状图。"""
    names = scheme_names or list(SCHEMES.keys())
    labels = [SCHEMES[name]["label"] for name in names]
    y_values = [values.get(name, 0.0) for name in names]
    colors = [SCHEMES[name]["color"] for name in names]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    bars = ax.bar(labels, y_values, color=colors, alpha=0.85)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.2f}",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=int(STAGE2_CONFIG["figure_dpi"]), bbox_inches="tight")
    plt.close(fig)


def plot_grouped_bar_chart(path: str,
                           grouped_values: Dict[str, Dict[str, float]],
                           title: str,
                           ylabel: str) -> None:
    """绘制按业务类型分组的柱状图。"""
    scheme_names = list(SCHEMES.keys())
    x = np.arange(len(FLOW_TYPES))
    width = 0.14
    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    for idx, scheme_name in enumerate(scheme_names):
        offsets = x + (idx - (len(scheme_names) - 1) / 2.0) * width
        y_values = [grouped_values.get(flow_type, {}).get(scheme_name, 0.0) for flow_type in FLOW_TYPES]
        ax.bar(
            offsets,
            y_values,
            width=width,
            label=SCHEMES[scheme_name]["label"],
            color=SCHEMES[scheme_name]["color"],
            alpha=0.85,
        )
    ax.set_title(title)
    ax.set_xlabel("业务类型")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(["Control", "Telemetry", "Video"])
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(frameon=True, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=int(STAGE2_CONFIG["figure_dpi"]), bbox_inches="tight")
    plt.close(fig)


def write_sweep_csv(path: str,
                    x_name: str,
                    x_values: List[float],
                    sweep_results: Dict[float, Dict[str, Dict[str, float]]]) -> None:
    """保存 sweep 结果。"""
    metric_names = [
        "packet_delivery_ratio",
        "deadline_satisfaction_ratio",
        "avg_total_delay",
        "avg_route_delay",
        "avg_waiting_delay",
        "resource_utilization",
        "replication_rate",
        "trigger_rate",
        "avg_reliability",
        "avg_slot_cost",
        "duplicate_elimination_rate",
        "avg_transmitted_copies",
        "avg_node_overlap",
        "avg_edge_overlap",
        "avg_replication_hop",
    ]
    for flow_type in FLOW_TYPES:
        metric_names.extend([
            f"{flow_type}_packet_delivery_ratio",
            f"{flow_type}_deadline_satisfaction_ratio",
        ])
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([x_name, "scheme", *metric_names])
        for x_value in x_values:
            for scheme_name in SCHEMES.keys():
                row = sweep_results[float(x_value)][scheme_name]
                writer.writerow([x_value, scheme_name, *[row.get(metric, 0.0) for metric in metric_names]])


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_experiment = STAGE2_CONFIG["experiment_dir"] or find_latest_experiment(script_dir)

    parser = argparse.ArgumentParser(description="第二部分 FRER + 时隙调度独立对比实验")
    parser.add_argument("--experiment-dir", type=str, default=default_experiment)
    parser.add_argument("--checkpoint-name", type=str, default=STAGE2_CONFIG["checkpoint_name"],
                        choices=["final_model.pth", "best_model.pth"])
    parser.add_argument("--episodes", type=int, default=int(STAGE2_CONFIG["num_episodes"]))
    parser.add_argument("--flow-counts", type=str, default=",".join(str(v) for v in STAGE2_CONFIG["flow_counts"]))
    parser.add_argument("--risk-thresholds", type=str, default=",".join(str(v) for v in STAGE2_CONFIG["risk_thresholds"]))
    parser.add_argument("--default-flow-count", type=int, default=int(STAGE2_CONFIG["default_flow_count"]))
    parser.add_argument("--default-risk-threshold", type=float, default=float(STAGE2_CONFIG["default_risk_threshold"]))
    parser.add_argument("--num-slots", type=int, default=int(STAGE2_CONFIG["num_slots"]))
    parser.add_argument("--deadline-scale", type=float, default=float(STAGE2_CONFIG["deadline_scale"]),
                        help="第二部分实验的 deadline 放宽系数，只影响本脚本生成的业务流")
    parser.add_argument("--enable-random-loss", dest="enable_random_loss", action="store_true",
                        help="开启链路随机丢包")
    parser.add_argument("--disable-random-loss", dest="enable_random_loss", action="store_false",
                        help="关闭链路随机丢包")
    parser.set_defaults(enable_random_loss=bool(STAGE2_CONFIG["random_loss_enabled"]))
    parser.add_argument("--loop-policy", type=str, default=str(STAGE2_CONFIG["loop_policy"]), choices=["soft", "hard"])
    parser.add_argument("--output-dir", type=str, default=STAGE2_CONFIG["output_dir"])
    parser.add_argument("--skip-flow-sweep", action="store_true")
    parser.add_argument("--skip-risk-sweep", action="store_true")
    args = parser.parse_args()

    if not args.experiment_dir or not os.path.isdir(args.experiment_dir):
        raise FileNotFoundError("未找到实验目录，请先训练模型或传入 --experiment-dir")

    config_path = os.path.join(args.experiment_dir, "config.json")
    checkpoint_path = os.path.join(args.experiment_dir, "checkpoints", args.checkpoint_name)
    if not os.path.exists(checkpoint_path) and args.checkpoint_name == "final_model.pth":
        checkpoint_path = os.path.join(args.experiment_dir, "checkpoints", "best_model.pth")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"未找到模型文件: {checkpoint_path}")

    env_config, agent_config = load_config(config_path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(script_dir, "runs", "stage2_frer_scheduling", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print("\nStage-2 FRER + scheduling comparison")
    print("=" * 72)
    print(f"Experiment: {args.experiment_dir}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Episodes per point: {args.episodes}")
    print(f"Random loss: {args.enable_random_loss}")
    print(f"Deadline scale: {args.deadline_scale}")
    print(f"Output: {output_dir}")

    summary: Dict[str, object] = {
        "experiment_dir": args.experiment_dir,
        "checkpoint_path": checkpoint_path,
        "episodes": int(args.episodes),
        "schemes": {name: SCHEMES[name]["label"] for name in SCHEMES.keys()},
        "num_slots": int(args.num_slots),
        "random_loss_enabled": bool(args.enable_random_loss),
        "deadline_scale": float(args.deadline_scale),
    }

    if not args.skip_flow_sweep:
        flow_counts = [int(float(item)) for item in args.flow_counts.split(",") if item.strip()]
        flow_sweep: Dict[float, Dict[str, Dict[str, float]]] = {}
        for idx, flow_count in enumerate(flow_counts):
            print(f"\n[flow_count] {flow_count}")
            results = evaluate_all_schemes(
                env_config=env_config,
                agent_config=agent_config,
                checkpoint_path=checkpoint_path,
                num_episodes=args.episodes,
                flow_count=flow_count,
                risk_threshold=float(args.default_risk_threshold),
                num_slots=args.num_slots,
                deadline_scale=float(args.deadline_scale),
                enable_random_loss=bool(args.enable_random_loss),
                loop_policy=args.loop_policy,
                seed_offset=idx * 10000,
            )
            flow_sweep[float(flow_count)] = results
            for scheme, stats in results.items():
                print(
                    f"  {SCHEMES[scheme]['label']}: "
                    f"PDR={stats['packet_delivery_ratio']:.2%}, "
                    f"DSR={stats['deadline_satisfaction_ratio']:.2%}, "
                    f"Delay={stats['avg_total_delay']:.2f}ms"
                )

        write_sweep_csv(os.path.join(output_dir, "stage2_flow_count_sweep.csv"), "flow_count", flow_counts, flow_sweep)
        plot_line_chart(
            os.path.join(output_dir, "stage2_flow_count_pdr.png"),
            flow_counts,
            {scheme: [flow_sweep[float(x)][scheme]["packet_delivery_ratio"] for x in flow_counts] for scheme in SCHEMES.keys()},
            "Packet Delivery Ratio vs Flow Count",
            "业务流数量",
            "分组交付率",
            ylim=(0, 1.05),
        )
        plot_line_chart(
            os.path.join(output_dir, "stage2_flow_count_delay.png"),
            flow_counts,
            {scheme: [flow_sweep[float(x)][scheme]["avg_total_delay"] for x in flow_counts] for scheme in SCHEMES.keys()},
            "Average End-to-End Delay vs Flow Count",
            "业务流数量",
            "平均端到端时延 / ms",
        )
        plot_line_chart(
            os.path.join(output_dir, "stage2_flow_count_control_dsr.png"),
            flow_counts,
            {scheme: [flow_sweep[float(x)][scheme]["control_deadline_satisfaction_ratio"] for x in flow_counts] for scheme in SCHEMES.keys()},
            "Control Flow DSR vs Flow Count",
            "业务流数量",
            "控制流 Deadline 满足率",
            ylim=(0, 1.05),
        )
        summary["flow_counts"] = flow_counts
        summary["flow_sweep"] = flow_sweep

        # 用默认业务流数量对应结果画资源柱状图。
        chosen_flow = float(args.default_flow_count if args.default_flow_count in flow_counts else flow_counts[min(len(flow_counts) - 1, 1)])
        resource_results = flow_sweep.get(chosen_flow, flow_sweep[float(flow_counts[0])])
        plot_bar_chart(
            os.path.join(output_dir, "stage2_scheduled_resource_utilization.png"),
            {scheme: resource_results[scheme]["resource_utilization"] for scheme in SCHEMES.keys()},
            "Scheduled Resource Utilization Comparison",
            "资源利用率",
            scheme_names=["S2_SINGLE_PRIORITY_SCHED", "S5_LOCAL_FRER_PRIORITY_SCHED"],
        )
        plot_bar_chart(
            os.path.join(output_dir, "stage2_slot_cost.png"),
            {scheme: resource_results[scheme]["avg_slot_cost"] for scheme in SCHEMES.keys()},
            "Average Slot Cost Comparison",
            "平均时隙开销",
        )
        plot_grouped_bar_chart(
            os.path.join(output_dir, "stage2_flow_type_dsr.png"),
            {
                flow_type: {
                    scheme: resource_results[scheme][f"{flow_type}_deadline_satisfaction_ratio"]
                    for scheme in SCHEMES.keys()
                }
                for flow_type in FLOW_TYPES
            },
            "Deadline Satisfaction Ratio by Flow Type",
            "Deadline 满足率",
        )

    if not args.skip_risk_sweep:
        risk_thresholds = [float(item) for item in args.risk_thresholds.split(",") if item.strip()]
        risk_sweep: Dict[float, Dict[str, Dict[str, float]]] = {}
        for idx, threshold in enumerate(risk_thresholds):
            print(f"\n[risk_threshold] {threshold}")
            results = evaluate_all_schemes(
                env_config=env_config,
                agent_config=agent_config,
                checkpoint_path=checkpoint_path,
                num_episodes=args.episodes,
                flow_count=int(args.default_flow_count),
                risk_threshold=threshold,
                num_slots=args.num_slots,
                deadline_scale=float(args.deadline_scale),
                enable_random_loss=bool(args.enable_random_loss),
                loop_policy=args.loop_policy,
                seed_offset=50000 + idx * 10000,
            )
            risk_sweep[float(threshold)] = results
            local = results["S4_LOCAL_FRER"]
            full = results["S5_LOCAL_FRER_PRIORITY_SCHED"]
            print(
                f"  Local-FRER: Trigger={local['trigger_rate']:.2%}, PDR={local['packet_delivery_ratio']:.2%}; "
                f"Full: Trigger={full['trigger_rate']:.2%}, PDR={full['packet_delivery_ratio']:.2%}"
            )

        write_sweep_csv(os.path.join(output_dir, "stage2_risk_threshold_sweep.csv"), "risk_threshold", risk_thresholds, risk_sweep)
        plot_line_chart(
            os.path.join(output_dir, "stage2_risk_trigger_rate.png"),
            risk_thresholds,
            {
                "S4_LOCAL_FRER": [risk_sweep[x]["S4_LOCAL_FRER"]["trigger_rate"] for x in risk_thresholds],
                "S5_LOCAL_FRER_PRIORITY_SCHED": [risk_sweep[x]["S5_LOCAL_FRER_PRIORITY_SCHED"]["trigger_rate"] for x in risk_thresholds],
            },
            "Replication Trigger Rate vs Risk Threshold",
            "风险阈值",
            "复制触发率",
            ylim=(0, 1.05),
        )
        plot_line_chart(
            os.path.join(output_dir, "stage2_risk_pdr.png"),
            risk_thresholds,
            {
                "S1_SINGLE_NO_SCHED": [risk_sweep[x]["S1_SINGLE_NO_SCHED"]["packet_delivery_ratio"] for x in risk_thresholds],
                "S3_SOURCE_FRER": [risk_sweep[x]["S3_SOURCE_FRER"]["packet_delivery_ratio"] for x in risk_thresholds],
                "S4_LOCAL_FRER": [risk_sweep[x]["S4_LOCAL_FRER"]["packet_delivery_ratio"] for x in risk_thresholds],
                "S5_LOCAL_FRER_PRIORITY_SCHED": [risk_sweep[x]["S5_LOCAL_FRER_PRIORITY_SCHED"]["packet_delivery_ratio"] for x in risk_thresholds],
            },
            "Packet Delivery Ratio vs Risk Threshold",
            "风险阈值",
            "分组交付率",
            ylim=(0, 1.05),
        )
        plot_line_chart(
            os.path.join(output_dir, "stage2_risk_dsr.png"),
            risk_thresholds,
            {
                "S1_SINGLE_NO_SCHED": [risk_sweep[x]["S1_SINGLE_NO_SCHED"]["deadline_satisfaction_ratio"] for x in risk_thresholds],
                "S3_SOURCE_FRER": [risk_sweep[x]["S3_SOURCE_FRER"]["deadline_satisfaction_ratio"] for x in risk_thresholds],
                "S4_LOCAL_FRER": [risk_sweep[x]["S4_LOCAL_FRER"]["deadline_satisfaction_ratio"] for x in risk_thresholds],
                "S5_LOCAL_FRER_PRIORITY_SCHED": [risk_sweep[x]["S5_LOCAL_FRER_PRIORITY_SCHED"]["deadline_satisfaction_ratio"] for x in risk_thresholds],
            },
            "Deadline Satisfaction Ratio vs Risk Threshold",
            "风险阈值",
            "Deadline 满足率",
            ylim=(0, 1.05),
        )
        summary["risk_thresholds"] = risk_thresholds
        summary["risk_sweep"] = risk_sweep

    summary_path = os.path.join(output_dir, "stage2_frer_scheduling_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
