"""Flow model and flow generator.

本文件对应第二阶段里的“业务流 Flow”概念。

在第一阶段路由训练中，环境主要关心“从源节点到目的节点怎么走”；
进入第二阶段后，路由不再只是抽象路径，还要服务不同类型的业务：
    - control：控制类业务，deadline 短，优先级高；
    - telemetry：遥测类业务，deadline 中等，优先级中等；
    - video：视频类业务，deadline 宽松，但带宽和包尺寸更大。

这些 Flow 字段会被 FRER 复制决策、时隙调度、deadline 统计共同使用。
"""

from dataclasses import dataclass
from random import Random
from typing import List, Optional


@dataclass
class Flow:
    """业务流数据结构。

    @dataclass 是 Python 的语法糖：它会根据下面声明的字段自动生成 __init__、
    __repr__ 等方法。因此可以直接写 Flow(flow_id=..., source=...) 来创建对象。

    字段含义：
        flow_id: 业务流编号，统计和 packet_id 会用到；
        source/destination: 源节点和目的节点；
        deadline: 端到端时延约束，单位 ms；
        priority: 优先级，数值越大越重要；
        bandwidth: 业务带宽需求，当前主要作为业务属性保留；
        packet_size: 单包大小，单位 bit，用于计算发送时延和需要占用多少时隙；
        flow_type: control/telemetry/video；
        reliability_target: 期望可靠性，FRER 判断是否需要复制时会用到；
        max_replication_degree: 最多允许几份副本，2 表示主副本+1个备用副本；
        period_ms: 周期业务的发送周期，当前主要作为扩展字段。
    """

    flow_id: int
    source: int
    destination: int
    deadline: float
    priority: int
    bandwidth: float
    packet_size: int
    flow_type: str
    reliability_target: float = 0.98
    max_replication_degree: int = 2
    period_ms: float = 20.0

    @property
    def priority_score(self) -> float:
        """调度优先级分数。

        分子 priority 越大，业务越重要；分母 deadline 越小，业务越紧急。
        所以控制流通常会有更高 priority_score，更容易被排到靠前时隙。

        max(self.deadline, 1e-6) 是防御式写法，避免 deadline 为 0 时除零。
        """
        return float(self.priority / max(self.deadline, 1e-6))

    @property
    def deadline_ms(self) -> float:
        """deadline 的别名属性。

        @property 让 deadline_ms 可以像普通字段一样读取：
            flow.deadline_ms
        但底层仍然映射到 self.deadline，方便兼容不同模块的命名习惯。
        """
        return float(self.deadline)

    @deadline_ms.setter
    def deadline_ms(self, value: float) -> None:
        """deadline_ms 的赋值入口，写 flow.deadline_ms = x 时会同步更新 deadline。"""
        self.deadline = float(value)

    @property
    def packet_size_bits(self) -> int:
        """packet_size 的别名属性，明确单位是 bit。"""
        return int(self.packet_size)

    @packet_size_bits.setter
    def packet_size_bits(self, value: int) -> None:
        """packet_size_bits 的赋值入口，保证包大小保存为 int。"""
        self.packet_size = int(value)


def _sample_flow_type(rng: Random) -> str:
    """随机抽取业务类型。

    rng 是 random.Random(seed) 创建的独立随机数发生器。
    好处是：只要 seed 相同，生成的业务流序列就可复现，不会被别处的随机数影响。
    """
    roll = rng.random()
    if roll < 0.34:
        return "control"
    if roll < 0.67:
        return "telemetry"
    return "video"


def generate_flows(num_flows: int,
                   num_nodes: Optional[int] = None,
                   source: int = 0,
                   destination: Optional[int] = None,
                   seed: Optional[int] = None) -> List[Flow]:
    """生成一组随机业务流。

    参数：
        num_flows: 要生成多少条业务流；
        num_nodes: 节点数；如果 destination 没传，则默认取 num_nodes - 1；
        source/destination: 指定源/目的节点；
        seed: 随机种子，用于复现实验。

    返回：
        List[Flow]。类型注解里的 List[Flow] 表示“列表里每个元素都是 Flow 对象”。
    """
    rng = Random(seed)
    if destination is None:
        destination = (num_nodes - 1) if num_nodes is not None else 79

    flows: List[Flow] = []
    for flow_idx in range(1, max(1, int(num_flows)) + 1):
        flow_type = _sample_flow_type(rng)
        # 不同业务类型使用不同的 deadline/priority/bandwidth/packet_size 分布，
        # 这样调度和 FRER 才能体现“业务差异”，而不是所有包都一样。
        if flow_type == "control":
            deadline = rng.uniform(15.0, 30.0)
            priority = 3
            bandwidth = rng.uniform(1.0, 5.0)
            packet_size = rng.randint(64, 256) * 8
        elif flow_type == "telemetry":
            deadline = rng.uniform(30.0, 80.0)
            priority = 2
            bandwidth = rng.uniform(2.0, 8.0)
            packet_size = rng.randint(256, 512) * 8
        else:
            deadline = rng.uniform(80.0, 150.0)
            priority = 1
            bandwidth = rng.uniform(5.0, 20.0)
            packet_size = rng.randint(800, 1500) * 8

        # append(...) 表示把新建的 Flow 对象加入列表末尾。
        flows.append(Flow(
            flow_id=flow_idx,
            source=source,
            destination=destination,
            deadline=float(deadline),
            priority=int(priority),
            bandwidth=float(bandwidth),
            packet_size=int(packet_size),
            flow_type=flow_type,
        ))

    return flows
