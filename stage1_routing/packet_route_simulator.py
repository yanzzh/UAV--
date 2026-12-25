"""Sequential packet-level routing on a time-varying FANET.

This module is intentionally separate from FRER.  It models the first
research part only: each packet is routed hop by hop, packets share the
environment's queues and clock, and the topology evolves between packets
according to elapsed communication time.
"""

from dataclasses import dataclass, field
import copy
from typing import Dict, Iterable, List, Optional

import numpy as np

from common.packet import Packet
from stage1_routing.routing_metrics import summarize_packet_results


@dataclass
class PacketRouteResult:
    """Observable result of routing one packet."""

    packet: Packet
    success: bool
    on_time: bool
    reason: str
    total_delay_ms: float
    hop_count: int
    path: List[int] = field(default_factory=list)
    hop_trace: List[Dict[str, object]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "packet_id": self.packet.packet_id,
            "flow_id": self.packet.flow_id,
            "success": self.success,
            "on_time": self.on_time,
            "reason": self.reason,
            "total_delay_ms": self.total_delay_ms,
            "hop_count": self.hop_count,
            "path": list(self.path),
            "hop_trace": list(self.hop_trace),
            "transmission_attempts": sum(bool(row['info'].get('attempted_transmission', False)) for row in self.hop_trace),
        }


class PacketRouteSimulator:
    """Route packets sequentially with a trained next-hop agent."""

    def __init__(self, env, agent, max_steps: Optional[int] = None):
        self.env = env
        self.agent = agent
        self.max_steps = int(max_steps or env.max_steps)

    def route_packet(self, packet: Packet, training: bool = False) -> PacketRouteResult:
        """Route one packet without resetting the network topology.

        ``start_packet`` resets only per-packet route state.  The environment
        clock, node positions and queues continue from the previous packet.
        """
        self.env.start_packet(packet)
        hop_trace: List[Dict[str, object]] = []
        info: Dict[str, object] = {"reason": "not_started", "delay": 0.0, "hops": 0}

        for _ in range(self.max_steps):
            obs = self.env.prepare_decision_observation()
            previous_node = int(self.env.current_node)
            if float(np.sum(obs["candidate_mask"])) <= 0.0:
                action = 0
                decision = None
            else:
                action = self.agent.select_action(obs, training=training)
                decision = copy.deepcopy(getattr(self.agent, 'last_decision', None))

            _, _, done, info = self.env.step(
                action,
                return_state=False,
                packet_size_bits=packet.size_bits,
            )
            hop_trace.append({
                "decision": decision,
                "from": previous_node,
                "node": int(self.env.current_node),
                "simulation_time_ms": float(self.env.simulation_time_ms),
                "info": dict(info),
            })
            if done:
                break
        else:
            info = dict(info, reason='max_steps')

        reason = str(info.get("reason", "max_steps"))
        success = reason in {"success", "timeout_success"}
        on_time = reason == "success"
        if not success and packet.status != "DELIVERED":
            packet.mark_dropped(reason)

        return PacketRouteResult(
            packet=packet,
            success=success,
            on_time=on_time,
            reason=reason,
            total_delay_ms=float(info.get("delay", self.env.accumulated_delay)),
            hop_count=int(info.get("hops", self.env.hop_count)),
            path=list(packet.path),
            hop_trace=hop_trace,
        )

    def run_flow(self, flow, packet_count: int, training: bool = False,
                 inter_arrival_ms: Optional[float] = None) -> List[PacketRouteResult]:
        """Generate and route packets of one flow on one evolving network.

        By default the flow's ``period_ms`` separates packet arrivals.  An
        explicit interval is useful for controlled experiments and ablation
        studies.
        """
        results: List[PacketRouteResult] = []
        first_arrival_ms = float(self.env.simulation_time_ms)
        for sequence_number in range(1, max(0, int(packet_count)) + 1):
            interval = (getattr(flow, 'period_ms', 0.0)
                        if inter_arrival_ms is None else inter_arrival_ms)
            arrival_ms = first_arrival_ms + (sequence_number - 1) * max(0.0, float(interval))
            if arrival_ms > self.env.simulation_time_ms:
                self.env.advance_time(arrival_ms - self.env.simulation_time_ms)
            packet = Packet.from_flow(
                flow,
                sequence_number=sequence_number,
                creation_time_ms=arrival_ms,
            )
            results.append(self.route_packet(packet, training=training))
        return results

    def run_flows(self, flows: Iterable[object], packets_per_flow: int,
                  training: bool = False) -> List[PacketRouteResult]:
        """Route several flows sequentially on the same evolving network."""
        results: List[PacketRouteResult] = []
        for flow in flows:
            results.extend(self.run_flow(flow, packets_per_flow, training=training))
        return results

    @staticmethod
    def summarize(results: Iterable[PacketRouteResult]) -> Dict[str, object]:
        """Return common packet-level routing metrics."""
        return summarize_packet_results(results)
