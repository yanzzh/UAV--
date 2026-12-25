"""Path-level metrics for the first-stage packet router.

The functions in this module deliberately do not implement FRER.  They
describe one ordinary route so that later reliability experiments can reuse
the same path measurements without duplicating calculations.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PathMetrics:
    """Static/current-state measurements for one candidate path."""

    path: List[int]
    connected: bool
    hop_count: int
    total_delay_ms: float
    reliability: float
    stability: float
    deadline_margin_ms: Optional[float]
    bottleneck_bandwidth_mbps: float
    edge_metrics: List[Dict[str, float]] = field(default_factory=list)

    @property
    def deadline_satisfied(self) -> Optional[bool]:
        if self.deadline_margin_ms is None:
            return None
        return self.deadline_margin_ms >= 0.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "path": list(self.path),
            "connected": self.connected,
            "hop_count": self.hop_count,
            "total_delay_ms": self.total_delay_ms,
            "reliability": self.reliability,
            "stability": self.stability,
            "deadline_margin_ms": self.deadline_margin_ms,
            "deadline_satisfied": self.deadline_satisfied,
            "bottleneck_bandwidth_mbps": self.bottleneck_bandwidth_mbps,
            "edge_metrics": list(self.edge_metrics),
        }


def evaluate_path(env, path: Sequence[int], packet_size_bits: int = 12000,
                  deadline_ms: Optional[float] = None) -> PathMetrics:
    """Evaluate a path using the environment's current topology snapshot."""
    nodes = [int(node) for node in path]
    edge_metrics: List[Dict[str, float]] = []
    connected = len(nodes) >= 1
    total_delay = 0.0
    reliability = 1.0
    stability_values: List[float] = []
    bandwidths: List[float] = []

    for u, v in zip(nodes[:-1], nodes[1:]):
        if getattr(env, "_connectivity_mask", None) is None:
            env._refresh_topology_cache()
        edge_connected = bool(env._connectivity_mask[u, v])
        connected = connected and edge_connected
        if not edge_connected:
            edge_metrics.append({
                "from": float(u), "to": float(v), "connected": 0.0,
                "delay_ms": 0.0, "packet_loss": 1.0,
                "stability": 0.0, "bandwidth_mbps": 0.0,
            })
            reliability = 0.0
            continue

        link = env._estimate_link_quality_deterministic(u, v)
        tx_delay = env._transmission_delay_ms(link, packet_size_bits)
        hop_delay = float(link.delay + tx_delay)
        stability = float(env._estimate_link_stability(u, v))
        total_delay += hop_delay
        reliability *= max(0.0, 1.0 - float(link.packet_loss))
        stability_values.append(stability)
        bandwidths.append(float(link.bandwidth))
        edge_metrics.append({
            "from": float(u), "to": float(v), "connected": 1.0,
            "delay_ms": hop_delay, "packet_loss": float(link.packet_loss),
            "stability": stability, "bandwidth_mbps": float(link.bandwidth),
        })

    margin = None if deadline_ms is None else float(deadline_ms) - total_delay
    return PathMetrics(
        path=nodes,
        connected=connected,
        hop_count=max(0, len(nodes) - 1),
        total_delay_ms=float(total_delay),
        reliability=float(np.clip(reliability, 0.0, 1.0)),
        stability=float(np.mean(stability_values)) if stability_values else (1.0 if len(nodes) <= 1 else 0.0),
        deadline_margin_ms=margin,
        bottleneck_bandwidth_mbps=min(bandwidths) if bandwidths else 0.0,
        edge_metrics=edge_metrics,
    )


def summarize_packet_results(results: Iterable[object]) -> Dict[str, object]:
    """Aggregate PacketRouteResult-like objects into reproducible metrics."""
    items = list(results)
    if not items:
        return {
            "packet_count": 0, "success_rate": 0.0, "on_time_rate": 0.0,
            "avg_delay_ms": 0.0, "p95_delay_ms": 0.0, "avg_hops": 0.0,
            "reason_counts": {},
        }

    delays = np.asarray([float(item.total_delay_ms) for item in items], dtype=np.float64)
    hops = np.asarray([float(item.hop_count) for item in items], dtype=np.float64)
    reasons: Dict[str, int] = {}
    for item in items:
        reason = str(item.reason)
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "packet_count": len(items),
        "success_rate": float(np.mean([bool(item.success) for item in items])),
        "on_time_rate": float(np.mean([bool(item.on_time) for item in items])),
        "avg_delay_ms": float(np.mean(delays)),
        "p95_delay_ms": float(np.percentile(delays, 95)),
        "avg_hops": float(np.mean(hops)),
        "reason_counts": reasons,
    }

