"""Stage-2 FRER link-failure stress experiment.

This script isolates the main reliability claim of the second stage:
single-path forwarding is vulnerable to a lossy bottleneck link, while FRER
can deliver through an independent backup path. Delay and slot cost are
reported as the price paid for replication, not as the main optimization goal.
"""

import argparse
import csv
import json
import os
import random
from dataclasses import replace
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from stage1_routing.enhanced_routing_env import EnhancedRoutingEnv, ServiceClass
from common.flow import Flow, generate_flows


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


DEFAULT_CONFIG = {
    "num_episodes": 200,
    "flow_count": 30,
    "loss_levels": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    "deadline_scale": 4.0,
    "base_loss_scale": 0.25,
    "protected_flow_types": ["control", "telemetry"],
    "output_dir": None,
    "figure_dpi": 300,
}


SCHEMES = {
    "single": {"label": "Single-Path", "color": "#4D4D4D", "marker": "o"},
    "frer": {"label": "FRER Backup", "color": "#E41A1C", "marker": "s"},
    "recovery": {"label": "Backup Recovery", "color": "#377EB8", "marker": "^"},
    "edge_overlap": {"label": "Edge Overlap", "color": "#984EA3", "marker": "D"},
    "node_overlap": {"label": "Node Overlap", "color": "#4DAF4A", "marker": "x"},
    "efficiency": {"label": "PDR Gain / Extra Slot", "color": "#FF7F00", "marker": "p"},
}


def find_latest_experiment(script_dir: str, prefix: str = "ts_gnn_router_") -> Optional[str]:
    experiments_dir = os.path.join(script_dir, "experiments")
    if not os.path.isdir(experiments_dir):
        return None
    candidates = [
        os.path.join(experiments_dir, name)
        for name in os.listdir(experiments_dir)
        if name.startswith(prefix) and os.path.isdir(os.path.join(experiments_dir, name))
    ]
    return sorted(candidates)[-1] if candidates else None


def load_env_config(experiment_dir: Optional[str]) -> Dict:
    if not experiment_dir:
        return {}
    config_path = os.path.join(experiment_dir, "config.json")
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    env_config = dict(config.get("env_config", {}))
    if isinstance(env_config.get("service_class"), str):
        env_config["service_class"] = ServiceClass[env_config["service_class"]]
    return env_config


def scale_deadlines(flows: Sequence[Flow], scale: float) -> List[Flow]:
    return [replace(flow, deadline=float(flow.deadline) * float(scale)) for flow in flows]


def edge_key(u: int, v: int) -> Tuple[int, int]:
    return (int(u), int(v)) if int(u) <= int(v) else (int(v), int(u))


def build_graph(env: EnhancedRoutingEnv) -> nx.Graph:
    if getattr(env, "_connectivity_mask", None) is None:
        env._refresh_topology_cache()
    graph = nx.Graph()
    graph.add_nodes_from(range(env.num_nodes))
    rows, cols = np.where(np.triu(env._connectivity_mask, k=1))
    for u, v in zip(rows.tolist(), cols.tolist()):
        quality = env._estimate_link_quality_deterministic(int(u), int(v))
        graph.add_edge(int(u), int(v), weight=float(max(quality.delay, 1e-6)))
    return graph


def shortest_path(graph: nx.Graph, source: int, destination: int) -> Optional[List[int]]:
    try:
        return [int(node) for node in nx.shortest_path(graph, source, destination, weight="weight")]
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def choose_bottleneck_edge(env: EnhancedRoutingEnv, path: Sequence[int]) -> Optional[Tuple[int, int]]:
    edges = list(zip(path[:-1], path[1:]))
    if not edges:
        return None
    center = (len(edges) - 1) / 2.0

    def score(index_edge: Tuple[int, Tuple[int, int]]) -> Tuple[float, float]:
        index, (u, v) = index_edge
        quality = env._estimate_link_quality_deterministic(int(u), int(v))
        center_bonus = -abs(float(index) - center)
        return float(quality.packet_loss), center_bonus

    _, selected = max(enumerate(edges), key=score)
    return edge_key(selected[0], selected[1])


def backup_path_without_edge(graph: nx.Graph,
                             source: int,
                             destination: int,
                             blocked_edge: Tuple[int, int]) -> Optional[List[int]]:
    backup_graph = graph.copy()
    if backup_graph.has_edge(*blocked_edge):
        backup_graph.remove_edge(*blocked_edge)
    try:
        primary_on_original = shortest_path(graph, source, destination) or []
        primary_edges = path_edge_set(primary_on_original)
        primary_nodes = path_inner_node_set(primary_on_original)
        candidates = []
        for idx, path in enumerate(nx.shortest_simple_paths(backup_graph, source, destination, weight="weight")):
            path = [int(node) for node in path]
            edges = path_edge_set(path)
            nodes = path_inner_node_set(path)
            edge_overlap = len(edges & primary_edges) / max(len(primary_edges), 1)
            node_overlap = len(nodes & primary_nodes) / max(len(primary_nodes), 1)
            delay = sum(float(backup_graph[u][v].get("weight", 1.0)) for u, v in zip(path[:-1], path[1:]))
            candidates.append((edge_overlap, node_overlap, delay, len(path), path))
            if idx >= 24:
                break
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return candidates[0][-1]
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def path_edge_set(path: Sequence[int]) -> set:
    return {edge_key(u, v) for u, v in zip(path[:-1], path[1:])}


def path_inner_node_set(path: Sequence[int]) -> set:
    return {int(node) for node in path[1:-1]}


def path_overlap(primary_path: Sequence[int], backup_path: Optional[Sequence[int]]) -> Tuple[float, float]:
    if not backup_path:
        return 0.0, 0.0
    primary_edges = path_edge_set(primary_path)
    backup_edges = path_edge_set(backup_path)
    primary_nodes = path_inner_node_set(primary_path)
    backup_nodes = path_inner_node_set(backup_path)
    edge_overlap = len(primary_edges & backup_edges) / max(len(primary_edges), 1)
    node_overlap = len(primary_nodes & backup_nodes) / max(len(primary_nodes), 1)
    return float(edge_overlap), float(node_overlap)


def link_loss(env: EnhancedRoutingEnv,
              u: int,
              v: int,
              bottleneck_edge: Tuple[int, int],
              bottleneck_loss: float,
              base_loss_scale: float) -> float:
    if edge_key(u, v) == bottleneck_edge:
        return float(np.clip(bottleneck_loss, 0.0, 1.0))
    quality = env._estimate_link_quality_deterministic(int(u), int(v))
    return float(np.clip(float(quality.packet_loss) * float(base_loss_scale), 0.0, 1.0))


def path_delay(env: EnhancedRoutingEnv, path: Sequence[int]) -> float:
    delay = 0.0
    for u, v in zip(path[:-1], path[1:]):
        delay += float(env._estimate_link_quality_deterministic(int(u), int(v)).delay)
    return float(delay + max(len(path) - 1, 0))


def simulate_path_delivery(env: EnhancedRoutingEnv,
                           path: Sequence[int],
                           bottleneck_edge: Tuple[int, int],
                           bottleneck_loss: float,
                           base_loss_scale: float,
                           rng: random.Random) -> Tuple[bool, Optional[float]]:
    for u, v in zip(path[:-1], path[1:]):
        loss = link_loss(env, int(u), int(v), bottleneck_edge, bottleneck_loss, base_loss_scale)
        if rng.random() < loss:
            return False, None
    return True, path_delay(env, path)


def empty_metrics() -> Dict[str, float]:
    return {
        "packets": 0.0,
        "protected_packets": 0.0,
        "delivered": 0.0,
        "protected_delivered": 0.0,
        "on_time": 0.0,
        "delay_sum": 0.0,
        "delay_count": 0.0,
        "slot_cost_sum": 0.0,
        "copies_sum": 0.0,
        "backup_available": 0.0,
        "protected_primary_failures": 0.0,
        "protected_recovered_by_backup": 0.0,
        "edge_overlap_sum": 0.0,
        "node_overlap_sum": 0.0,
        "overlap_count": 0.0,
    }


def add_result(metrics: Dict[str, float],
               flow: Flow,
               delivered: bool,
               delay: Optional[float],
               slot_cost: int,
               copies: int,
               backup_available: bool,
               protected_types: set) -> None:
    protected = str(flow.flow_type) in protected_types
    metrics["packets"] += 1.0
    metrics["protected_packets"] += 1.0 if protected else 0.0
    metrics["delivered"] += 1.0 if delivered else 0.0
    metrics["protected_delivered"] += 1.0 if protected and delivered else 0.0
    metrics["on_time"] += 1.0 if delivered and delay is not None and delay <= float(flow.deadline) else 0.0
    metrics["slot_cost_sum"] += float(slot_cost)
    metrics["copies_sum"] += float(copies)
    metrics["backup_available"] += 1.0 if protected and backup_available else 0.0
    if delivered and delay is not None:
        metrics["delay_sum"] += float(delay)
        metrics["delay_count"] += 1.0


def finalize(metrics: Dict[str, float]) -> Dict[str, float]:
    packets = max(metrics["packets"], 1.0)
    protected_packets = max(metrics["protected_packets"], 1.0)
    return {
        "packet_delivery_ratio": metrics["delivered"] / packets,
        "protected_packet_delivery_ratio": metrics["protected_delivered"] / protected_packets,
        "deadline_satisfaction_ratio": metrics["on_time"] / packets,
        "avg_delivered_delay": metrics["delay_sum"] / max(metrics["delay_count"], 1.0),
        "avg_slot_cost": metrics["slot_cost_sum"] / packets,
        "avg_transmitted_copies": metrics["copies_sum"] / packets,
        "backup_availability": metrics["backup_available"] / protected_packets,
        "recovery_ratio": metrics["protected_recovered_by_backup"] / max(metrics["protected_primary_failures"], 1.0),
        "recovered_packet_ratio": metrics["protected_recovered_by_backup"] / protected_packets,
        "avg_edge_overlap": metrics["edge_overlap_sum"] / max(metrics["overlap_count"], 1.0),
        "avg_node_overlap": metrics["node_overlap_sum"] / max(metrics["overlap_count"], 1.0),
    }


def add_derived_metrics(results: Dict[str, Dict[str, float]]) -> None:
    single = results["single"]
    frer = results["frer"]
    pdr_gain = frer["packet_delivery_ratio"] - single["packet_delivery_ratio"]
    protected_pdr_gain = frer["protected_packet_delivery_ratio"] - single["protected_packet_delivery_ratio"]
    extra_slot_cost = frer["avg_slot_cost"] - single["avg_slot_cost"]
    extra_copies = frer["avg_transmitted_copies"] - single["avg_transmitted_copies"]
    frer["pdr_gain"] = pdr_gain
    frer["protected_pdr_gain"] = protected_pdr_gain
    frer["extra_slot_cost"] = extra_slot_cost
    frer["extra_transmitted_copies"] = extra_copies
    frer["pdr_gain_per_extra_slot"] = pdr_gain / max(extra_slot_cost, 1e-9)
    frer["protected_pdr_gain_per_extra_slot"] = protected_pdr_gain / max(extra_slot_cost, 1e-9)


def evaluate_loss_level(env_config: Dict,
                        loss_level: float,
                        num_episodes: int,
                        flow_count: int,
                        deadline_scale: float,
                        base_loss_scale: float,
                        protected_types: set,
                        seed_offset: int) -> Dict[str, Dict[str, float]]:
    accum = {"single": empty_metrics(), "frer": empty_metrics()}

    for episode in range(max(1, int(num_episodes))):
        seed = int(seed_offset) + episode
        random.seed(seed)
        np.random.seed(seed)

        env = EnhancedRoutingEnv(env_config)
        env.reset()
        graph = build_graph(env)
        primary_path = shortest_path(graph, int(env.source), int(env.destination))
        if not primary_path or len(primary_path) < 2:
            continue
        bottleneck = choose_bottleneck_edge(env, primary_path)
        if bottleneck is None:
            continue
        backup_path = backup_path_without_edge(graph, int(env.source), int(env.destination), bottleneck)
        backup_available = backup_path is not None and len(backup_path) >= 2
        edge_overlap, node_overlap = path_overlap(primary_path, backup_path)

        flows = generate_flows(
            num_flows=int(flow_count),
            num_nodes=env.num_nodes,
            source=env.source,
            destination=env.destination,
            seed=seed,
        )
        flows = scale_deadlines(flows, deadline_scale)

        for flow in flows:
            single_rng = random.Random(seed * 10000 + flow.flow_id * 10 + 1)
            delivered, delay = simulate_path_delivery(
                env, primary_path, bottleneck, loss_level, base_loss_scale, single_rng
            )
            add_result(
                accum["single"],
                flow,
                delivered=delivered,
                delay=delay,
                slot_cost=max(len(primary_path) - 1, 0),
                copies=1,
                backup_available=backup_available,
                protected_types=protected_types,
            )

            protected = str(flow.flow_type) in protected_types
            if protected and backup_available:
                primary_rng = random.Random(seed * 10000 + flow.flow_id * 10 + 2)
                backup_rng = random.Random(seed * 10000 + flow.flow_id * 10 + 3)
                p_ok, p_delay = simulate_path_delivery(
                    env, primary_path, bottleneck, loss_level, base_loss_scale, primary_rng
                )
                b_ok, b_delay = simulate_path_delivery(
                    env, backup_path, bottleneck, loss_level, base_loss_scale, backup_rng
                )
                delays = [item for item in [p_delay if p_ok else None, b_delay if b_ok else None] if item is not None]
                frer_delivered = bool(delays)
                frer_delay = min(delays) if delays else None
                frer_slot_cost = max(len(primary_path) - 1, 0) + max(len(backup_path) - 1, 0)
                copies = 2
                if not p_ok:
                    accum["frer"]["protected_primary_failures"] += 1.0
                    if b_ok:
                        accum["frer"]["protected_recovered_by_backup"] += 1.0
                accum["frer"]["edge_overlap_sum"] += edge_overlap
                accum["frer"]["node_overlap_sum"] += node_overlap
                accum["frer"]["overlap_count"] += 1.0
            else:
                frer_rng = random.Random(seed * 10000 + flow.flow_id * 10 + 4)
                frer_delivered, frer_delay = simulate_path_delivery(
                    env, primary_path, bottleneck, loss_level, base_loss_scale, frer_rng
                )
                frer_slot_cost = max(len(primary_path) - 1, 0)
                copies = 1

            add_result(
                accum["frer"],
                flow,
                delivered=frer_delivered,
                delay=frer_delay,
                slot_cost=frer_slot_cost,
                copies=copies,
                backup_available=backup_available,
                protected_types=protected_types,
            )

    finalized = {name: finalize(values) for name, values in accum.items()}
    add_derived_metrics(finalized)
    return finalized


def plot_line(path: str,
              x_values: List[float],
              series: Dict[str, List[float]],
              title: str,
              ylabel: str,
              ylim: Optional[Tuple[float, float]] = None) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for name, values in series.items():
        style = SCHEMES.get(name, {})
        ax.plot(
            x_values,
            values,
            label=style.get("label", name),
            color=style.get("color"),
            marker=style.get("marker", "o"),
            linewidth=1.8,
            markersize=5,
            markerfacecolor="none" if style.get("marker") == "o" else None,
        )
    ax.set_title(title)
    ax.set_xlabel("Bottleneck link loss probability")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)
    ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=int(DEFAULT_CONFIG["figure_dpi"]), bbox_inches="tight")
    plt.close(fig)


def write_csv(path: str,
              loss_levels: List[float],
              results: Dict[float, Dict[str, Dict[str, float]]]) -> None:
    metrics = [
        "packet_delivery_ratio",
        "protected_packet_delivery_ratio",
        "deadline_satisfaction_ratio",
        "avg_delivered_delay",
        "avg_slot_cost",
        "avg_transmitted_copies",
        "backup_availability",
        "recovery_ratio",
        "recovered_packet_ratio",
        "avg_edge_overlap",
        "avg_node_overlap",
        "pdr_gain",
        "protected_pdr_gain",
        "extra_slot_cost",
        "extra_transmitted_copies",
        "pdr_gain_per_extra_slot",
        "protected_pdr_gain_per_extra_slot",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["bottleneck_loss", "scheme", *metrics])
        for loss in loss_levels:
            for scheme in ["single", "frer"]:
                row = results[float(loss)][scheme]
                writer.writerow([loss, scheme, *[row.get(metric, 0.0) for metric in metrics]])


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_experiment = find_latest_experiment(script_dir)

    parser = argparse.ArgumentParser(description="Stage-2 FRER bottleneck link failure experiment")
    parser.add_argument("--experiment-dir", type=str, default=default_experiment)
    parser.add_argument("--episodes", type=int, default=int(DEFAULT_CONFIG["num_episodes"]))
    parser.add_argument("--flow-count", type=int, default=int(DEFAULT_CONFIG["flow_count"]))
    parser.add_argument("--loss-levels", type=str, default=",".join(str(v) for v in DEFAULT_CONFIG["loss_levels"]))
    parser.add_argument("--deadline-scale", type=float, default=float(DEFAULT_CONFIG["deadline_scale"]))
    parser.add_argument("--base-loss-scale", type=float, default=float(DEFAULT_CONFIG["base_loss_scale"]))
    parser.add_argument("--protected-flow-types", type=str, default=",".join(DEFAULT_CONFIG["protected_flow_types"]))
    parser.add_argument("--output-dir", type=str, default=DEFAULT_CONFIG["output_dir"])
    args = parser.parse_args()

    env_config = load_env_config(args.experiment_dir)
    loss_levels = [float(item) for item in args.loss_levels.split(",") if item.strip()]
    protected_types = {item.strip() for item in args.protected_flow_types.split(",") if item.strip()}

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or os.path.join(script_dir, "runs", "stage2_link_failure_frer", timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print("\nStage-2 FRER bottleneck link failure experiment")
    print("=" * 72)
    print(f"Experiment config: {args.experiment_dir or 'EnhancedRoutingEnv defaults'}")
    print(f"Episodes per point: {args.episodes}")
    print(f"Flows per episode: {args.flow_count}")
    print(f"Protected flow types: {sorted(protected_types)}")
    print(f"Output: {output_dir}")

    results: Dict[float, Dict[str, Dict[str, float]]] = {}
    for idx, loss in enumerate(loss_levels):
        print(f"\n[bottleneck_loss] {loss:.2f}")
        stats = evaluate_loss_level(
            env_config=env_config,
            loss_level=loss,
            num_episodes=int(args.episodes),
            flow_count=int(args.flow_count),
            deadline_scale=float(args.deadline_scale),
            base_loss_scale=float(args.base_loss_scale),
            protected_types=protected_types,
            seed_offset=idx * 100000,
        )
        results[float(loss)] = stats
        gain = stats["frer"]["packet_delivery_ratio"] - stats["single"]["packet_delivery_ratio"]
        print(
            f"  Single PDR={stats['single']['packet_delivery_ratio']:.2%}; "
            f"FRER PDR={stats['frer']['packet_delivery_ratio']:.2%}; "
            f"gain={gain:.2%}; "
            f"recovery={stats['frer']['recovery_ratio']:.2%}; "
            f"extra_slot={stats['frer']['extra_slot_cost']:.2f}"
        )

    write_csv(os.path.join(output_dir, "stage2_link_failure_sweep.csv"), loss_levels, results)

    plot_line(
        os.path.join(output_dir, "stage2_link_failure_pdr.png"),
        loss_levels,
        {
            "single": [results[x]["single"]["packet_delivery_ratio"] for x in loss_levels],
            "frer": [results[x]["frer"]["packet_delivery_ratio"] for x in loss_levels],
        },
        "Packet Delivery Ratio under Bottleneck Link Loss",
        "Packet delivery ratio",
        ylim=(0, 1.05),
    )
    plot_line(
        os.path.join(output_dir, "stage2_link_failure_protected_pdr.png"),
        loss_levels,
        {
            "single": [results[x]["single"]["protected_packet_delivery_ratio"] for x in loss_levels],
            "frer": [results[x]["frer"]["protected_packet_delivery_ratio"] for x in loss_levels],
        },
        "Protected Flow Delivery under Bottleneck Link Loss",
        "Control/Telemetry delivery ratio",
        ylim=(0, 1.05),
    )
    plot_line(
        os.path.join(output_dir, "stage2_link_failure_gain.png"),
        loss_levels,
        {
            "frer": [
                results[x]["frer"]["packet_delivery_ratio"] - results[x]["single"]["packet_delivery_ratio"]
                for x in loss_levels
            ],
        },
        "FRER Delivery Gain under Bottleneck Link Loss",
        "PDR gain over single path",
        ylim=(0, 1.05),
    )
    plot_line(
        os.path.join(output_dir, "stage2_link_failure_recovery_ratio.png"),
        loss_levels,
        {
            "recovery": [results[x]["frer"]["recovery_ratio"] for x in loss_levels],
        },
        "Backup Recovery Ratio after Primary Path Failure",
        "Recovered packets / primary-path failures",
        ylim=(0, 1.05),
    )
    plot_line(
        os.path.join(output_dir, "stage2_link_failure_efficiency.png"),
        loss_levels,
        {
            "efficiency": [results[x]["frer"]["protected_pdr_gain_per_extra_slot"] for x in loss_levels],
        },
        "Reliability Gain per Extra Slot Cost",
        "Protected PDR gain / extra slot",
    )
    plot_line(
        os.path.join(output_dir, "stage2_link_failure_path_overlap.png"),
        loss_levels,
        {
            "edge_overlap": [results[x]["frer"]["avg_edge_overlap"] for x in loss_levels],
            "node_overlap": [results[x]["frer"]["avg_node_overlap"] for x in loss_levels],
        },
        "Primary-Backup Path Overlap",
        "Overlap ratio",
        ylim=(0, 1.05),
    )
    plot_line(
        os.path.join(output_dir, "stage2_link_failure_slot_cost.png"),
        loss_levels,
        {
            "single": [results[x]["single"]["avg_slot_cost"] for x in loss_levels],
            "frer": [results[x]["frer"]["avg_slot_cost"] for x in loss_levels],
        },
        "Slot Cost under Bottleneck Link Loss",
        "Average slot cost",
    )
    plot_line(
        os.path.join(output_dir, "stage2_link_failure_delay.png"),
        loss_levels,
        {
            "single": [results[x]["single"]["avg_delivered_delay"] for x in loss_levels],
            "frer": [results[x]["frer"]["avg_delivered_delay"] for x in loss_levels],
        },
        "Delivered Packet Delay under Bottleneck Link Loss",
        "Average delivered delay / ms",
    )

    summary = {
        "experiment_dir": args.experiment_dir,
        "episodes": int(args.episodes),
        "flow_count": int(args.flow_count),
        "loss_levels": loss_levels,
        "deadline_scale": float(args.deadline_scale),
        "base_loss_scale": float(args.base_loss_scale),
        "protected_flow_types": sorted(protected_types),
        "schemes": {name: value["label"] for name, value in SCHEMES.items()},
        "results": results,
    }
    summary_path = os.path.join(output_dir, "stage2_link_failure_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
