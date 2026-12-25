"""Packet-level data structures used by the routing simulator."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Packet:
    """A single data packet moving through the FANET.

    All time values are milliseconds and ``size_bits`` is measured in bits.
    ``path`` is appended by the forwarding environment after every hop.
    """

    packet_id: str
    flow_id: int
    source: int
    destination: int
    size_bits: int
    deadline_ms: float
    priority: int = 0
    creation_time_ms: float = 0.0
    current_time_ms: Optional[float] = None
    current_node: Optional[int] = None
    path: List[int] = field(default_factory=list)
    status: str = "QUEUED"
    delivered_time_ms: Optional[float] = None

    @classmethod
    def from_flow(cls, flow, sequence_number: int,
                  creation_time_ms: float = 0.0) -> "Packet":
        """Create one packet from the existing Flow model."""
        flow_id = int(getattr(flow, "flow_id"))
        size_bits = getattr(flow, "packet_size_bits", None)
        if size_bits is None:
            size_bits = getattr(flow, "packet_size")
        deadline_ms = getattr(flow, "deadline_ms", None)
        if deadline_ms is None:
            deadline_ms = getattr(flow, "deadline")
        return cls(
            packet_id=f"flow-{flow_id}-packet-{int(sequence_number)}",
            flow_id=flow_id,
            source=int(getattr(flow, "source")),
            destination=int(getattr(flow, "destination")),
            size_bits=int(size_bits),
            deadline_ms=float(deadline_ms),
            priority=int(getattr(flow, "priority", 0)),
            creation_time_ms=float(creation_time_ms),
        )

    def __post_init__(self) -> None:
        self.size_bits = max(1, int(self.size_bits))
        self.deadline_ms = float(self.deadline_ms)
        if self.current_time_ms is None:
            self.current_time_ms = float(self.creation_time_ms)
        if self.current_node is None:
            self.current_node = int(self.source)
        if not self.path:
            self.path = [int(self.current_node)]

    @property
    def deadline_remaining_ms(self) -> float:
        """Remaining deadline budget at the current timestamp."""
        current_time = self.delivered_time_ms
        if current_time is None:
            current_time = self.current_time_ms
        return self.deadline_ms - (float(current_time) - self.creation_time_ms)

    def forward_to(self, node_id: int) -> None:
        self.current_node = int(node_id)
        self.path.append(int(node_id))
        self.status = "FORWARDED"

    def mark_delivered(self, time_ms: float) -> None:
        self.delivered_time_ms = float(time_ms)
        self.status = "DELIVERED"

    def mark_dropped(self, reason: str = "DROPPED") -> None:
        self.status = str(reason).upper()
