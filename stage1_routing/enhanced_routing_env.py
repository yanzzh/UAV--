"""
================================================================================
文件名: enhanced_routing_env.py
文件作用: 构建时间敏感性路由仿真环境
================================================================================

【核心功能】
1. 模拟无人机节点的动态自组网络拓扑
2. 实现RSSI、SNR、丢包率、延迟等链路质量模型
3. 支持多业务类型(EMERGENCY/REAL_TIME/NORMAL/BACKGROUND)
4. 实现Deadline时间约束和路由决策逻辑

【主要类】
- ServiceClass: 业务优先级枚举类(4种)
- LinkQuality: 链路质量数据类(包含5个物理指标)
- EnhancedRoutingEnv: 主环境类(包含reset、step等方法)

【数据流程】
初始化 → reset(生成拓扑) → step(执行动作) → 返回新状态/奖励/完成标志

【物理模型】
- 节点运动: 每个节点有速度向量，每step更新位置并检查边界
- 信号模型: RSSI = -30 - 20*log10(distance/10) (自由空间路径损耗)
- 网络模型: 距离越远 → RSSI↓、SNR↓、丢包率↑、延迟↑
================================================================================
"""
import random                                    # Python随机模块，用于生成随机数
import numpy as np                              # NumPy，用于矩阵运算和数值计算
import networkx as nx                           # NetworkX，用于图论算法(判断连通性)
import copy
from enum import Enum                           # Python Enum，用于定义枚举类型
from dataclasses import dataclass               # Python数据类装饰器，简化类定义
from typing import List, Tuple, Dict, Optional # Python类型提示，用于代码可读性


# ================================================================================
# 【模块1】业务优先级定义 - 将四种业务类型映射到枚举值
# ================================================================================
class ServiceClass(Enum):
    """
    业务优先级分类 - 用于设置不同的时间限制(Deadline)
    值越小优先级越高
    """
    EMERGENCY = 0      # 紧急业务：救援、告警 (最高优先级，Deadline最短)
    REAL_TIME = 1      # 实时业务：视频流、远程控制 (中等优先级)
    NORMAL = 2         # 常规业务：数据文件传输 (低优先级)
    BACKGROUND = 3     # 后台业务：日志同步 (最低优先级，Deadline最长)


# ================================================================================
# 【模块2】链路质量数据类 - 存储一条链路的五个物理指标
# ================================================================================
@dataclass                                                      # @dataclass装饰器自动生成__init__等方法
class LinkQuality:
    """
    链路质量参数 - 用@dataclass装饰器简化数据类定义
    用来存储两个节点之间单条链路的5个物理指标
    """
    rssi: float           # RSSI(接收信号强度指示) 范围: -100 ~ -30 dBm
                          #   越接近-30越好(信号强)，越接近-100越差(信号弱)
    snr: float            # SNR(信噪比) 范围: 0 ~ 40 dB
                          #   数值越大越好(噪声少)
    packet_loss: float    # 丢包率 范围: 0 ~ 1
                          #   0表示没丢包，1表示全部丢包
    delay: float          # 传输延迟 单位: ms
                          #   包括传播延迟+处理延迟+队列延迟
    bandwidth: float      # 可用带宽 单位: Mbps
                          #   链路上可用的带宽大小
    
    def get_score(self) -> float:
        """
        【核心方法】计算综合链路质量评分
        
        功能: 将5个物理指标加权汇总成1个0~1的评分
        返回值: float，范围0~1，数值越大链路越好
        
        算法:
          1. RSSI归一化: (-100~-30) → (0~1)
          2. SNR归一化: (0~40) → (0~1)
          3. 可靠性 = 1 - 丢包率: (0~1)
          4. 延迟变换: 1/(1+delay/100)，转换为0~1
          5. 加权求和: RSSI×0.3 + SNR×0.3 + 可靠性×0.2 + 延迟×0.2
          6. 裁剪: 结果限制在[0,1]范围
        """
        # RSSI从dBm转为0-1分数: -100dBm→0分，-30dBm→1分
        rssi_norm = (self.rssi + 100) / 70  # 分母70 = (-30) - (-100)
        
        # SNR从dB转为0-1分数: 0dB→0分，40dB→1分
        snr_norm = self.snr / 40
        
        # 综合评分 = 各指标加权平均
        score = (rssi_norm * 0.3 +                  # 信号强度权重30%
                 snr_norm * 0.3 +                   # 信噪比权重30%
                 (1 - self.packet_loss) * 0.2 +     # 可靠性权重20% (用1-丢包率表示)
                 (1 / (1 + self.delay / 100)) * 0.2) # 延迟权重20% (越小越好)
        
        # np.clip确保结果在[0,1]范围，防止数据异常导致超出范围
        return np.clip(score, 0, 1)



# ================================================================================
# 【模块3】主环境类 - 实现路由仿真的核心逻辑
# ================================================================================
class EnhancedRoutingEnv:
    """
    增强版路由环境 - 实现与AI智能体的交互接口
    
    主要职责:
    1. 管理10个节点的拓扑状态(位置、速度、邻接关系)
    2. 实现Markov决策过程(状态转移、奖励计算)
    3. 支持多业务类型和时间约束
    4. 提供强化学习的标准接口(reset、step、get_action_mask)
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        【初始化方法】创建环境对象，设置所有参数
        
        参数:
            config: 字典，包含环境超参数(可选，未提供则用默认值)
        
        执行流程:
            1. 定义默认配置字典(包含8个参数)
            2. 将自定义config与默认值合并(自定义优先级高)
            3. 从config中逐个提取参数存入self
            4. 初始化所有节点状态变量为None或空集
        """
        # 【步骤1】定义默认环境参数字典
        default_config = {
            'num_nodes': 40,                      # 网络节点总数
            'area_size': 10000.0,                  # 区域大小(m)，网络区域为10000×10000 m正方形
            'comm_range': 2000.0,                  # 通信范围(m)，两节点距离≤2000m时可通信
            'max_topology_init_attempts': 300,     # 拓扑初始化最大重试次数，避免极端情况下卡住
            'require_connected_topology': True,    # reset时是否重采样直到源到目的可达
            'enable_connected_topology_fallback': True,  # 重采样失败后是否启用保底连通拓扑
            'max_neighbors': 8,                   # 最多观测的邻居数(动作空间维度)
            'neighbor_feature_dim': 15,           # 每个邻居的特征维度（加入两跳前瞻后从10提升到15）
            'graph_max_nodes': 25,                # TS-GNN局部子图最大节点数（当前节点+1-hop+2-hop）
            'graph_node_feature_dim': 11,         # 图节点特征维度
            'graph_edge_feature_dim': 7,          # 图边特征维度
            'max_steps': 30,                      # 单局游戏最多步数
            'node_speed_range': (10, 30),          # 节点速度范围(m/s)，10-30 m/s对应UAV速度
            'service_class': ServiceClass.REAL_TIME,  # 业务类型，默认实时业务
            'deadline': 350.0,                    # 时间限制(ms)，路由必须在350ms内完成
            'default_packet_size_bits': 12000,    # 未绑定具体Packet时使用的默认包大小
            'enable_time_driven_mobility': True,  # 按实际链路传输耗时推进节点位置
            'no_neighbor_wait_ms': 5.0,           # 暂时无邻居时等待后再尝试
            # 队列拥塞模型参数
            'enable_queue_dynamics': True,        # 是否启用队列累积效应
            'queue_alpha': 0.8,                   # 每单位队列长度额外时延(ms)
            'queue_reference_ms': 10.0,           # 到达/服务参数以每10ms为单位
            'reward_mode': 'original',            # original 或 progress，用于单因素消融
            'simulation_revision': 'time_queue_v2',
            'strict_deadline': False,
            'sample_link_loss': False,
            'align_link_observation': False,
            'explicit_queue_events': False,       # event simulator owns queue waiting
            'prefer_unvisited': False,           # single-factor development ablation
            'always_include_destination_neighbor': False,  # avoid truncating direct destination hop
            'enforce_hop_deadline_feasibility': False,     # filter hops exceeding remaining budget
            'enable_local_load_features': False,           # add 1-hop busy/budget-fraction features
            'exclude_self_from_queue_obs': False,          # exclude current deciding packet from node_queue
            'queue_bg_arrival_rate': 0.3,         # 每步背景到达(泊松率)
            'queue_service_rate': (0.4, 1.2),     # 每节点每步服务能力范围
            'queue_max': 80.0,                    # 队列上限，防止数值爆炸
            'queue_state_norm': 20.0,             # 状态归一化尺度
            # 抗回环配置
            'enable_recent_visit_hard_mask': True,  # 是否启用“最近访问硬掩码”
            'recent_visit_cooldown_steps': 3,       # 最近访问冷却步数（冷却内禁止再次选择）
        }
        
        # 【步骤2】合并config：自定义参数覆盖默认值
        # {**dict1, **dict2} 是字典解包语法，后面的dict2会覆盖dict1的相同键
        self.config = {**default_config, **(config or {})}
        if self.config.get('enable_local_load_features', False):
            if config is None or 'graph_node_feature_dim' not in config:
                self.config['graph_node_feature_dim'] = 13
            if config is None or 'graph_edge_feature_dim' not in config:
                self.config['graph_edge_feature_dim'] = 9
            if self.config['graph_node_feature_dim'] != 13 or self.config['graph_edge_feature_dim'] != 9:
                raise ValueError('enable_local_load_features requires graph_node_feature_dim=13 and graph_edge_feature_dim=9')
        # (config or {}) 是短路求值：若config为None则用空字典
        
        # 【步骤3】从config中提取参数，存入类属性
        self.num_nodes = self.config['num_nodes']                      # 40个节点
        self.area_size = self.config['area_size']                      # 10000m × 10000m
        self.comm_range = self.config['comm_range']                    # 2000m通信范围
        self.max_topology_init_attempts = int(self.config['max_topology_init_attempts'])
        self.require_connected_topology = bool(self.config['require_connected_topology'])
        self.enable_connected_topology_fallback = bool(self.config['enable_connected_topology_fallback'])
        self.max_neighbors = self.config['max_neighbors']              # 最多8个邻居
        self.neighbor_feature_dim = self.config['neighbor_feature_dim']
        self.graph_max_nodes = self.config['graph_max_nodes']
        self.graph_node_feature_dim = self.config['graph_node_feature_dim']
        self.graph_edge_feature_dim = self.config['graph_edge_feature_dim']
        self.max_steps = self.config['max_steps']                      # 单局最多30步
        
        # 时间敏感参数
        self.service_class = self.config['service_class']              # 业务类型
        self.deadline = self.config['deadline']                        # 500ms时限
        self.default_packet_size_bits = max(1, int(self.config['default_packet_size_bits']))
        self.enable_time_driven_mobility = bool(self.config['enable_time_driven_mobility'])
        self.no_neighbor_wait_ms = max(0.0, float(self.config['no_neighbor_wait_ms']))

        # 队列拥塞参数
        self.enable_queue_dynamics = self.config['enable_queue_dynamics']
        self.queue_alpha = self.config['queue_alpha']
        self.queue_bg_arrival_rate = self.config['queue_bg_arrival_rate']
        self.queue_service_rate = self.config['queue_service_rate']
        self.queue_max = self.config['queue_max']
        self.queue_state_norm = self.config['queue_state_norm']
        self.enable_recent_visit_hard_mask = self.config['enable_recent_visit_hard_mask']
        self.recent_visit_cooldown_steps = self.config['recent_visit_cooldown_steps']
        
        # 【步骤4】初始化起终点(固定位置)
        self.source = 0                          # 起点固定为节点0
        self.destination = self.num_nodes - 1   # 终点固定最后一个节点
        
        # 【步骤5】初始化节点拓扑状态(空值，等待reset()时初始化)
        self.node_positions = None               # 各节点的xyz坐标，shape: (10, 2)
        self.node_velocities = None              # 各节点的速度向量(vx,vy)，shape: (10, 2)
        self.node_speeds = None                  # 各节点的速度大小(标量)，shape: (10,)
        
        # 【步骤6】初始化路由过程状态变量(每个reset重置)
        self.current_node = None                 # AI当前所在节点编号
        self.visited = set()                     # 已访问的节点集合(用于防止回路)
        self.visited_times: Dict[int, int] = {} # 节点最后访问时刻(step编号)，用于时间衰减惩罚
        self.step_count = 0                      # 当前局已走的步数
        self.accumulated_delay = 0.0             # 累积的路由延迟(ms)
        self.simulation_time_ms = 0.0            # 仿真时钟(ms)，由数据包传输事件推进
        self.current_packet_id = None            # 当前绑定的数据包编号(可选)
        self.current_packet = None               # 当前绑定的数据包对象(可选)
        self.current_packet_size_bits = self.default_packet_size_bits
        self.hop_count = 0                       # 已跳过的节点数

        # 队列状态
        self.node_queue = None                   # 各节点队列长度，shape: (num_nodes,)
        self.node_service_rates = None           # 各节点服务速率，shape: (num_nodes,)
        self.node_busy_remaining_ms = None       # 各节点半双工剩余忙时长(ms)，shape: (num_nodes,)
        
        # 【步骤7】时间衰减 visited 约束参数
        self.visited_decay_tau = 3.0             # 时间常数(steps)：从5.0降到3.0，衰减更快
        self.visited_decay_lambda = 1.0          # 惩罚权重：控制惩罚强度
        
        # 【步骤8】初始化缓存(优化性能)
        self.link_quality_cache: Dict[Tuple[int, int], LinkQuality] = {}
        # 字典用来缓存已计算过的链路质量，避免重复计算
        self._cached_action_neighbors: Optional[List[Tuple[int, LinkQuality]]] = None
        self._distance_matrix: Optional[np.ndarray] = None
        self._connectivity_mask: Optional[np.ndarray] = None
        self._deterministic_link_cache: Dict[Tuple[int, int], LinkQuality] = {}
        self._deterministic_neighbors_cache: Dict[Tuple[int, Optional[int]], List[Tuple[int, LinkQuality]]] = {}

        # 【步骤9】拓扑初始化统计
        self.topology_stats = {
            'total_resets': 0,
            'total_init_attempts': 0,
            'total_single_shot_connected': 0,
            'total_retry_connected': 0,
            'total_fallback_invocations': 0,
            'total_fallback_compact_invocations': 0,
        }
        self.last_topology_init_info = {
            'attempts': 0,
            'single_shot_connected': False,
            'retry_connected': False,
            'used_fallback': False,
            'used_compact_fallback': False,
        }
        
    def reset(self, service_class: Optional[ServiceClass] = None):
        """
        【核心方法】重置环境为新一局的初始状态
        
        功能: 生成新的网络拓扑、初始化节点位置和速度、清空路由状态
        
        参数:
            service_class: 可选，新业务类型(不提供则保持旧类型)
        
        返回值:
            初始状态向量(52维NumPy数组)，用于训练AI
        
        执行流程:
            1. 更新业务类型(如果提供)
            2. 根据业务类型设置deadline
            3. 循环生成随机拓扑直到满足连通性(保证一定有解)
            4. 初始化路由状态变量(清空visited、重置计数器)
            5. 计算并返回初始观测状态
        """
        # 【步骤1】支持动态更换业务类型(不必restart环境)
        if service_class is not None:
            self.service_class = service_class

        # 【步骤1.5】deadline策略
        # - 显式传入service_class时：按业务默认deadline切换
        # - 未传入时：保持配置文件中的deadline（例如严格对标场景350ms）
        if isinstance(self.service_class, str):
            self.service_class = ServiceClass[self.service_class]

        deadline_map = {
            ServiceClass.EMERGENCY: 150.0,
            ServiceClass.REAL_TIME: 300.0,
            ServiceClass.NORMAL: 600.0,
            ServiceClass.BACKGROUND: 1200.0,
        }

        if service_class is not None:
            self.deadline = deadline_map[self.service_class]
        else:
            self.deadline = float(self.config.get('deadline', deadline_map[self.service_class]))
        
        # 【步骤2】生成拓扑（可选：重采样连通）
        topology_connected = False
        init_attempts = 0
        single_shot_connected = False
        used_fallback = False
        used_compact_fallback = False

        if self.require_connected_topology:
            for attempt_idx in range(self.max_topology_init_attempts):
                self._initialize_topology()
                init_attempts += 1
                if self._is_connected():
                    topology_connected = True
                    if attempt_idx == 0:
                        single_shot_connected = True
                    break
        else:
            self._initialize_topology()
            init_attempts = 1
            topology_connected = self._is_connected()
            single_shot_connected = topology_connected

        # 保底生成连通拓扑，避免极端情况下reset阶段无限重试
        if (not topology_connected) and self.require_connected_topology and self.enable_connected_topology_fallback:
            used_fallback = True
            used_compact_fallback = self._initialize_connected_topology()

        # 【步骤2.5】更新拓扑初始化统计信息
        self.topology_stats['total_resets'] += 1
        self.topology_stats['total_init_attempts'] += init_attempts
        self.topology_stats['total_single_shot_connected'] += int(single_shot_connected)
        self.topology_stats['total_retry_connected'] += int(topology_connected and not single_shot_connected)
        self.topology_stats['total_fallback_invocations'] += int(used_fallback)
        self.topology_stats['total_fallback_compact_invocations'] += int(used_compact_fallback)
        self.last_topology_init_info = {
            'attempts': init_attempts,
            'single_shot_connected': single_shot_connected,
            'retry_connected': bool(topology_connected and not single_shot_connected),
            'used_fallback': used_fallback,
            'used_compact_fallback': used_compact_fallback,
        }
        # 【步骤3】初始化路由状态
        self.current_node = self.source          # AI从起点开始(节点0)
        self.step_count = 0                      # 步数计数器清零
        self.visited = set([self.source])        # visited集合初始化为只包含起点
        self.visited_times = {self.source: 0}   # 记录起点在step 0时被访问
        self.accumulated_delay = 0.0             # 累积延迟清零
        self.simulation_time_ms = 0.0
        self.current_packet_id = None
        self.current_packet = None
        self.current_packet_size_bits = self.default_packet_size_bits
        self.hop_count = 0                       # 跳数清零
        self._invalidate_topology_cache()

        # 初始化队列状态
        if self.enable_queue_dynamics:
            min_srv, max_srv = self.queue_service_rate
            self.node_queue = np.zeros(self.num_nodes, dtype=np.float32)
            self.node_service_rates = np.random.uniform(min_srv, max_srv, self.num_nodes).astype(np.float32)
        else:
            self.node_queue = np.zeros(self.num_nodes, dtype=np.float32)
            self.node_service_rates = np.ones(self.num_nodes, dtype=np.float32)
        self.node_busy_remaining_ms = np.zeros(self.num_nodes, dtype=np.float32)
        
        # 【步骤4】计算并返回初始状态
        self._refresh_topology_cache()
        return self._get_state()                 # 返回状态向量

    def bind_packet(self, packet) -> None:
        """Bind a packet to the current routing episode.

        The environment intentionally uses duck typing here so existing
        training and evaluation code can keep calling ``reset()`` unchanged.
        """
        self.current_packet_id = getattr(packet, 'packet_id', None)
        self.current_packet = packet
        self.current_packet_size_bits = max(
            1, int(getattr(packet, 'size_bits', self.default_packet_size_bits))
        )
        if hasattr(packet, 'deadline_ms'):
            self.deadline = float(packet.deadline_ms)

    def start_packet(self, packet) -> None:
        """Start a new packet while preserving the evolving network state.

        Unlike ``reset()``, this method does not regenerate node positions or
        clear queues.  It resets only the per-packet route state, which allows
        consecutive packets of a flow to observe different topologies.
        """
        self.bind_packet(packet)
        self.source = int(packet.source)
        self.destination = int(packet.destination)
        packet.current_node = int(self.source)
        packet.path = [int(self.source)]
        packet.status = 'QUEUED'
        packet.delivered_time_ms = None
        # The packet stream assigns creation time when the packet is created.
        # Preserve it so end-to-end delay includes any time spent waiting in
        # the stream, rather than restarting the deadline at every hop.
        if not hasattr(packet, 'creation_time_ms'):
            packet.creation_time_ms = float(self.simulation_time_ms)
        if hasattr(packet, 'current_time_ms'):
            packet.current_time_ms = float(self.simulation_time_ms)
        self.current_node = self.source
        self.step_count = 0
        self.visited = {self.source}
        self.visited_times = {self.source: 0}
        self.accumulated_delay = max(0.0, self.simulation_time_ms - packet.creation_time_ms)
        self.hop_count = 0
        self._cached_action_neighbors = None
        self._invalidate_topology_cache()
        self._refresh_topology_cache()

    def _transmission_delay_ms(self, link_quality: LinkQuality,
                               packet_size_bits: Optional[int] = None) -> float:
        """Return packet serialization delay for a link.

        Mbps is million bits per second, so bits / (Mbps * 1000) is ms.
        """
        size_bits = max(1, int(packet_size_bits or self.current_packet_size_bits))
        bandwidth_mbps = max(float(link_quality.bandwidth), 1e-6)
        return float(size_bits / (bandwidth_mbps * 1000.0))

    def _advance_simulation_time(self, elapsed_ms: float) -> None:
        """Advance the clock and move UAVs by the elapsed communication time."""
        elapsed_ms = max(0.0, float(elapsed_ms))
        self.simulation_time_ms += elapsed_ms
        if elapsed_ms > 0:
            self._update_queues(elapsed_ms=elapsed_ms)
        if self.current_packet is not None and hasattr(self.current_packet, 'current_time_ms'):
            self.current_packet.current_time_ms = float(self.simulation_time_ms)
        if self.enable_time_driven_mobility and elapsed_ms > 0.0:
            self._update_positions(dt=elapsed_ms / 1000.0)

    def advance_time(self, elapsed_ms: float) -> None:
        """Advance network time between packet arrivals.

        This is used by the packet-stream evaluator.  It deliberately does
        not reset the topology or route state; only mobility, the shared
        queue state, and the simulation clock continue to evolve.
        """
        elapsed_ms = max(0.0, float(elapsed_ms))
        if elapsed_ms <= 0.0:
            return
        self._advance_simulation_time(elapsed_ms)
    

    def _initialize_topology(self):
        """初始化网络拓扑（包含节点移动）"""
        # 随机生成节点位置
        self.node_positions = np.random.rand(self.num_nodes, 2) * self.area_size
        
        # 固定起终点位置（对角）
        src_pos, dst_pos = self._get_endpoint_positions()
        self.node_positions[self.source] = src_pos
        self.node_positions[self.destination] = dst_pos
        
        # 生成节点速度（方向随机，速度在范围内）
        speed_min, speed_max = self.config['node_speed_range']
        self.node_speeds = np.random.uniform(speed_min, speed_max, self.num_nodes)
        angles = np.random.uniform(0, 2 * np.pi, self.num_nodes)
        # 计算速度向量(vx, vy)
        self.node_velocities = np.zeros((self.num_nodes, 2))
        self.node_velocities[:, 0] = self.node_speeds * np.cos(angles)
        self.node_velocities[:, 1] = self.node_speeds * np.sin(angles)
        
        # 起终点保持静止
        self.node_velocities[self.source] = 0
        self.node_velocities[self.destination] = 0

    def _initialize_connected_topology(self) -> bool:
        """保底生成一张保证源到目的可达的拓扑，避免reset阶段无限重试。"""
        # 先初始化随机拓扑和速度
        self._initialize_topology()

        src_pos, dst_pos = self._get_endpoint_positions()
        self.node_positions[self.source] = src_pos
        self.node_positions[self.destination] = dst_pos

        # 估算需要的中继数，确保每段长度明显小于通信半径
        dist = float(np.linalg.norm(dst_pos - src_pos))
        safe_hop = max(self.comm_range * 0.75, 1.0)
        required_relays = max(int(np.ceil(dist / safe_hop)) - 1, 0)
        available_relays = max(self.num_nodes - 2, 0)
        relay_count = min(required_relays, available_relays)

        if relay_count > 0:
            direction = dst_pos - src_pos
            relay_ids = list(range(1, 1 + relay_count))
            jitter_scale = min(self.comm_range * 0.1, self.area_size * 0.02)

            for k, node_id in enumerate(relay_ids, start=1):
                ratio = k / (relay_count + 1)
                base = src_pos + direction * ratio
                jitter = np.random.uniform(-jitter_scale, jitter_scale, size=2)
                pos = np.clip(base + jitter, 0.0, self.area_size)
                self.node_positions[node_id] = pos

        # 保底失败时，直接拉近全图，确保一定可达
        used_compact_fallback = False
        if not self._is_connected():
            used_compact_fallback = True
            self.node_positions = np.random.rand(self.num_nodes, 2) * (self.area_size * 0.35)
            self.node_positions[self.source] = src_pos
            self.node_positions[self.destination] = np.array([
                min(src_pos[0] + self.comm_range * 0.8, self.area_size),
                min(src_pos[1] + self.comm_range * 0.8, self.area_size),
            ], dtype=np.float32)
        return used_compact_fallback

    def _get_endpoint_positions(self) -> Tuple[np.ndarray, np.ndarray]:
        """根据区域大小自适应生成源点和终点。"""
        margin = max(self.area_size * 0.1, self.comm_range * 0.5)
        src_pos = np.array([margin, margin], dtype=np.float32)
        dst_pos = np.array([self.area_size - margin, self.area_size - margin], dtype=np.float32)
        return src_pos, dst_pos

    def _invalidate_topology_cache(self):
        """拓扑变化后清空所有与距离、邻接、链路估计相关的缓存。"""
        self.link_quality_cache.clear()
        self._cached_action_neighbors = None
        self._distance_matrix = None
        self._connectivity_mask = None
        self._deterministic_link_cache.clear()
        self._deterministic_neighbors_cache.clear()

    def _refresh_topology_cache(self):
        """基于当前位置一次性刷新距离矩阵和连通矩阵，避免后续重复O(N^2)计算。"""
        if self.node_positions is None:
            self._distance_matrix = None
            self._connectivity_mask = None
            return

        deltas = self.node_positions[:, None, :] - self.node_positions[None, :, :]
        self._distance_matrix = np.linalg.norm(deltas, axis=-1)
        self._connectivity_mask = self._distance_matrix <= self.comm_range
        np.fill_diagonal(self._connectivity_mask, False)
   
    def _is_connected(self) -> bool:
        """检查源节点到目的节点是否连通"""
        self._refresh_topology_cache()
        G = nx.Graph()
        G.add_nodes_from(range(self.num_nodes))

        edge_rows, edge_cols = np.where(np.triu(self._connectivity_mask, k=1))
        G.add_edges_from(zip(edge_rows.tolist(), edge_cols.tolist()))
        
        return nx.has_path(G, self.source, self.destination)
    
    def _get_distance(self, i: int, j: int) -> float:
        """计算两节点间距离"""
        if self._distance_matrix is not None:
            return float(self._distance_matrix[i, j])
        return np.linalg.norm(self.node_positions[i] - self.node_positions[j])

    def _estimate_link_quality_deterministic(self, node_i: int, node_j: int) -> LinkQuality:
        """基于期望值估计链路质量（用于状态前瞻，避免随机噪声污染决策特征）"""
        cache_key = (node_i, node_j)
        cached_quality = self._deterministic_link_cache.get(cache_key)
        if cached_quality is not None:
            return cached_quality

        dist = self._get_distance(node_i, node_j)

        rssi = -20 - 20 * np.log10(max(dist / 10, 1))
        rssi = np.clip(rssi, -100, -30)

        snr = 40 * (1 - dist / self.comm_range)
        snr = np.clip(snr, 0, 40)    

        base_loss = (dist / self.comm_range) ** 2 * 0.1
        packet_loss = np.clip(base_loss + 0.025, 0, 0.5)

        propagation_delay = dist / 300000.0  # meters / (meters per millisecond)
        processing_delay = 3.0
        if self.config['explicit_queue_events']:
            queue_delay = 0.0
        elif self.enable_queue_dynamics and self.node_queue is not None:
            queue_length = float(self.node_queue[node_j])
            queue_delay = queue_length * self.queue_alpha + 1.0
        else:
            queue_delay = 3.0

        delay = propagation_delay + processing_delay + queue_delay
        bandwidth = 10 * (1 - dist / self.comm_range) * (1 - packet_loss)

        quality = LinkQuality(rssi, snr, packet_loss, delay, bandwidth)
        self._deterministic_link_cache[cache_key] = quality
        return quality

    def _get_neighbors_for_node(self, node_id: int, top_k: Optional[int] = None,
                                deterministic: bool = True) -> List[Tuple[int, LinkQuality]]:
        """获取任意节点的邻居列表（支持确定性链路估计，用于两跳前瞻）"""
        cache_key = (node_id, top_k)
        if deterministic:
            cached_neighbors = self._deterministic_neighbors_cache.get(cache_key)
            if cached_neighbors is not None:
                return cached_neighbors

        neighbors = []

        if self._connectivity_mask is None:
            self._refresh_topology_cache()

        candidate_ids = np.flatnonzero(self._connectivity_mask[node_id])
        for other_id in candidate_ids.tolist():
            if deterministic:
                link_quality = self._estimate_link_quality_deterministic(node_id, other_id)
            else:
                link_quality = self._calculate_link_quality(node_id, other_id)
            neighbors.append((other_id, link_quality))

        neighbors.sort(key=lambda x: x[1].get_score(), reverse=True)
        neighbors = neighbors[:(top_k or self.max_neighbors)]
        if deterministic:
            self._deterministic_neighbors_cache[cache_key] = neighbors
        return neighbors

    def _estimate_link_stability(self, node_i: int, node_j: int, horizon: float = 3.0) -> float:
        """估计链路短期稳定性，越接近1表示未来若干步更可能保持可达"""
        relative_pos = self.node_positions[node_j] - self.node_positions[node_i]
        relative_vel = self.node_velocities[node_j] - self.node_velocities[node_i]

        current_dist = np.linalg.norm(relative_pos)
        if current_dist >= self.comm_range:
            return 0.0

        future_relative_pos = relative_pos + relative_vel * horizon
        future_dist = np.linalg.norm(future_relative_pos)

        current_margin = np.clip(1.0 - current_dist / self.comm_range, 0.0, 1.0)
        future_margin = np.clip(1.0 - future_dist / self.comm_range, 0.0, 1.0)
        return float(np.clip(0.5 * current_margin + 0.5 * future_margin, 0.0, 1.0))

    def _estimate_remaining_delay(self, node_id: int, exclude_node: Optional[int] = None) -> float:
        """估计从某节点到终点的剩余时延，用于时限余量判断"""
        if node_id == self.destination:
            return 0.0

        candidate_neighbors = self._get_neighbors_for_node(node_id, deterministic=True)
        if exclude_node is not None:
            candidate_neighbors = [(nid, lq) for nid, lq in candidate_neighbors if nid != exclude_node]

        dist_to_dest = self._get_distance(node_id, self.destination)
        expected_hops_left = max(1.0, dist_to_dest / max(self.comm_range * 0.65, 1.0))

        if candidate_neighbors:
            top_neighbors = candidate_neighbors[:min(3, len(candidate_neighbors))]
            best_delay = min(link.delay for _, link in top_neighbors)
            avg_quality = float(np.mean([link.get_score() for _, link in top_neighbors]))
            branching_penalty = 6.0 * (1.0 - min(len(candidate_neighbors), self.max_neighbors) / self.max_neighbors)
            quality_penalty = (1.0 - avg_quality) * 10.0
        else:
            best_delay = 35.0
            branching_penalty = 25.0
            quality_penalty = 18.0

        return float(expected_hops_left * best_delay + branching_penalty + quality_penalty)

    def _get_candidate_routing_features(self, current_node: int, neighbor_id: int,
                                        link_quality: Optional[LinkQuality] = None) -> Dict[str, float]:
        """提取某候选下一跳的前瞻路由特征"""
        if link_quality is None:
            link_quality = self._estimate_link_quality_deterministic(current_node, neighbor_id)
        # 距离进展：当前节点到目的地的距离与候选邻居到目的地的距离之差，归一化为[-1,1]，再映射到[0.5,1]（更接近目的地更高分）
        current_dist = self._get_distance(current_node, self.destination)
        neighbor_dist = self._get_distance(neighbor_id, self.destination)
        progress = np.clip((current_dist - neighbor_dist) / max(self.comm_range, 1e-6), -1.0, 1.0)
        progress_score = np.clip(0.5 + 0.5 * progress, 0.0, 1.0)
        # 两跳前瞻：候选邻居的邻居中距离目的地最近的一个与当前节点距离目的地的差值，归一化为[-1,1]，再映射到[0.5,1]（更接近目的地更高分）
        forward_neighbors = self._get_neighbors_for_node(neighbor_id, deterministic=True)
        forward_neighbors = [(nid, lq) for nid, lq in forward_neighbors if nid != current_node]
        forward_options_ratio = np.clip(len(forward_neighbors) / self.max_neighbors, 0.0, 1.0)
        # 两跳前瞻质量：候选邻居的邻居中链路质量最高的一个，归一化为[0,1]（链路质量越好分数越高）
        if forward_neighbors:
            best_forward_dist = min(self._get_distance(nid, self.destination) for nid, _ in forward_neighbors)
            two_hop_progress = np.clip((current_dist - best_forward_dist) / max(2 * self.comm_range, 1e-6), -1.0, 1.0)
            best_two_hop_progress = np.clip(0.5 + 0.5 * two_hop_progress, 0.0, 1.0)
            best_forward_quality = max(lq.get_score() for _, lq in forward_neighbors)
        else:
            best_two_hop_progress = 0.0
            best_forward_quality = 0.0
        # 链路稳定性评分：基于当前距离和未来位置预测的稳定性评分，越接近1表示未来若干步更可能保持可达
        stability_score = self._estimate_link_stability(current_node, neighbor_id)
        predicted_total_delay = self.accumulated_delay + link_quality.delay + self._estimate_remaining_delay(
            neighbor_id, exclude_node=current_node
        )
        # 时限余量评分：基于当前累计延迟、候选链路延迟和剩余路径预估延迟的总和与deadline的关系，越接近1表示更有余量
        slack_score = np.clip((self.deadline - predicted_total_delay) / self.deadline, 0.0, 1.0)

        return {
            'progress_score': float(progress_score),
            'forward_options_ratio': float(forward_options_ratio),
            'best_two_hop_progress': float(best_two_hop_progress),
            'best_forward_quality': float(best_forward_quality),
            'stability_score': float(stability_score),
            'slack_score': float(slack_score),
        }

    def _build_graph_node_feature(self, node_id: int, current_node: int,
                                  remaining_time_ratio: float,
                                  one_hop_nodes: set) -> np.ndarray:
        """构造TS-GNN局部子图中的节点特征"""
        max_speed = self.config['node_speed_range'][1]
        queue_norm = float(self.node_queue[node_id]) / self.queue_state_norm if self.node_queue is not None else 0.0
        dist_to_dest_ratio = self._get_distance(node_id, self.destination) / max(self.area_size * np.sqrt(2), 1e-6)
        visited_penalty = self.get_visited_decay_penalty(node_id, self.step_count)

        feature_values = [
            self.node_positions[node_id][0] / self.area_size,
            self.node_positions[node_id][1] / self.area_size,
            self.node_velocities[node_id][0] / max_speed,
            self.node_velocities[node_id][1] / max_speed,
            np.clip(queue_norm, 0.0, 1.0),                          # 队列状态归一化特征
            np.clip(dist_to_dest_ratio, 0.0, 1.0),                  # 距离目的地的归一化特征
            np.clip(remaining_time_ratio, 0.0, 1.0),                # 距离时限的归一化特征
            np.clip(visited_penalty, 0.0, 1.0),                     # 最近访问的衰减惩罚特征
            1.0 if node_id == self.destination else 0.0,            #是否为目的节点
            1.0 if node_id == current_node else 0.0,                #是否为当前节点    
            1.0 if node_id in one_hop_nodes else 0.0,               #是否为当前节点的一跳邻居
        ]
        if self.config.get('enable_local_load_features', False):
            busy_rem = float(self.node_busy_remaining_ms[node_id]) if self.node_busy_remaining_ms is not None else 0.0
            feature_values.extend([
                1.0 if busy_rem > 0.0 else 0.0,
                np.clip(busy_rem / max(self.deadline, 1e-6), 0.0, 1.0),
            ])
        feature = np.array(feature_values, dtype=np.float32)

        return feature

    def get_graph_observation(self) -> Dict[str, np.ndarray]:
        """获取TS-GNN-Router使用的局部子图观测（1-hop + 2-hop）"""
        current_neighbors = self._cached_action_neighbors if self._cached_action_neighbors is not None else self._get_neighbors()
        decision_links = dict(current_neighbors)
        one_hop_nodes = [neighbor_id for neighbor_id, _ in current_neighbors[:self.max_neighbors]]
        one_hop_set = set(one_hop_nodes)

        selected_nodes = [self.current_node]
        selected_nodes.extend(one_hop_nodes)

        second_hop_nodes = []
        max_second_hop = max(0, self.graph_max_nodes - len(selected_nodes))
        for neighbor_id in one_hop_nodes:
            neighbor_neighbors = self._get_neighbors_for_node(neighbor_id, top_k=self.graph_max_nodes, deterministic=True)
            for two_hop_id, _ in neighbor_neighbors:
                if two_hop_id == self.current_node:
                    continue
                if two_hop_id in one_hop_set:
                    continue
                if two_hop_id in second_hop_nodes:
                    continue
                second_hop_nodes.append(two_hop_id)
                if len(second_hop_nodes) >= max_second_hop:
                    break
            if len(second_hop_nodes) >= max_second_hop:
                break

        selected_nodes.extend(second_hop_nodes)
        selected_nodes = selected_nodes[:self.graph_max_nodes]
        node_to_local = {node_id: idx for idx, node_id in enumerate(selected_nodes)}

        node_features = np.zeros((self.graph_max_nodes, self.graph_node_feature_dim), dtype=np.float32)
        node_mask = np.zeros(self.graph_max_nodes, dtype=np.float32)
        edge_features = np.zeros((self.graph_max_nodes, self.graph_max_nodes, self.graph_edge_feature_dim), dtype=np.float32)
        edge_mask = np.zeros((self.graph_max_nodes, self.graph_max_nodes), dtype=np.float32)
        candidate_mask = np.zeros(self.max_neighbors, dtype=np.float32)
        candidate_node_indices = -np.ones(self.max_neighbors, dtype=np.int64)

        remaining_time_ratio = (self.deadline - self.accumulated_delay) / self.deadline

        for local_idx, node_id in enumerate(selected_nodes):
            node_mask[local_idx] = 1.0
            node_features[local_idx] = self._build_graph_node_feature(
                node_id=node_id,
                current_node=self.current_node,
                remaining_time_ratio=remaining_time_ratio,
                one_hop_nodes=one_hop_set,
            )

        for action_idx, (neighbor_id, _) in enumerate(current_neighbors[:self.max_neighbors]):
            if neighbor_id in node_to_local:
                candidate_mask[action_idx] = 1.0
                candidate_node_indices[action_idx] = node_to_local[neighbor_id]
        candidate_mask *= np.asarray(self._neighbor_action_mask(current_neighbors), dtype=np.float32)

        for src_node in selected_nodes:
            src_local = node_to_local[src_node]
            neighbors = self._get_neighbors_for_node(src_node, top_k=self.graph_max_nodes, deterministic=True)

            for dst_node, link_quality in neighbors:
                if dst_node not in node_to_local:
                    continue

                dst_local = node_to_local[dst_node]
                edge_mask[src_local, dst_local] = 1.0
                if self.config['align_link_observation'] and src_node == self.current_node and dst_node in decision_links:
                    link_quality = decision_links[dst_node]
                observed_delay = float(link_quality.delay)
                if self.config['align_link_observation']:
                    observed_delay += self._transmission_delay_ms(link_quality)

                progress = (self._get_distance(src_node, self.destination) - self._get_distance(dst_node, self.destination)) / max(self.comm_range, 1e-6)
                stability = self._estimate_link_stability(src_node, dst_node)

                edge_values = [
                    np.clip(link_quality.get_score(), 0.0, 1.0),
                    np.clip(observed_delay / self.deadline, 0.0, 2.0),
                    np.clip(1.0 - link_quality.packet_loss, 0.0, 1.0),
                    np.clip(link_quality.bandwidth / 10.0, 0.0, 1.0),
                    np.clip(stability, 0.0, 1.0),
                    np.clip(0.5 + 0.5 * progress, 0.0, 1.0),
                    1.0 if dst_node == self.destination else 0.0,
                ]
                if self.config.get('enable_local_load_features', False):
                    remaining_budget = max(float(self.deadline - self.accumulated_delay), 1e-6)
                    rx_busy = float(self.node_busy_remaining_ms[dst_node]) if self.node_busy_remaining_ms is not None else 0.0
                    edge_values.extend([
                        np.clip(observed_delay / remaining_budget, 0.0, 2.0),
                        np.clip(rx_busy / remaining_budget, 0.0, 2.0),
                    ])
                edge_features[src_local, dst_local] = np.array(edge_values, dtype=np.float32)

        return {
            'node_features': node_features,
            'node_mask': node_mask,
            'edge_features': edge_features,
            'edge_mask': edge_mask,
            'candidate_mask': candidate_mask,
            'candidate_node_indices': candidate_node_indices,
        }

    def prepare_decision_observation(self) -> Dict[str, np.ndarray]:
        """为GNN决策准备观测，并缓存动作邻居映射，避免重复调用 get_action_mask()+get_graph_observation()。"""
        self._cached_action_neighbors = self._get_neighbors()
        return self.get_graph_observation()
    
    def _update_positions(self, dt: float = 0.1):
        """更新节点位置（时间步长dt秒）"""
        for i in range(self.num_nodes):
            if i in [self.source, self.destination]:
                continue
            
            # 位置更新
            raw = self.node_positions[i] + self.node_velocities[i] * dt
            phase = np.mod(raw, 2.0 * self.area_size)
            new_pos = np.minimum(phase, 2.0 * self.area_size - phase)
            velocity = self.node_velocities[i] * np.where(phase < self.area_size, 1., -1.)
            # Preserve overshoot, including multiple reflections. Clamping at
            # the boundary made trajectories depend on event segmentation.
            velocity = np.where(np.isclose(new_pos, 0., atol=1e-10, rtol=0.), np.abs(velocity), velocity)
            velocity = np.where(np.isclose(new_pos, self.area_size, atol=1e-10, rtol=0.), -np.abs(velocity), velocity)
            self.node_positions[i] = new_pos
            self.node_velocities[i] = velocity

        self._invalidate_topology_cache()
        self._refresh_topology_cache()
    
    def _calculate_link_quality(self, node_i: int, node_j: int) -> LinkQuality:
        """计算链路质量"""
        dist = self._get_distance(node_i, node_j)
        
        # RSSI模型：自由空间路径损耗
        # RSSI = P_tx - FSPL，其中 FSPL = 20*log10(d) + 20*log10(f) + 32.44
        # 简化：RSSI ≈ -20 - 20*log10(d/10)
        rssi = -20 - 20 * np.log10(max(dist / 10, 1))
        rssi = np.clip(rssi, -100, -30)
        
        # SNR：与距离负相关，加噪声
        snr = 40 * (1 - dist / self.comm_range) + np.random.normal(0, 2)
        snr = np.clip(snr, 0, 40)
        
        # 丢包率：距离越远越高
        base_loss = (dist / self.comm_range) ** 2 * 0.1
        packet_loss = np.clip(base_loss + np.random.uniform(0, 0.05), 0, 0.5)
        
        # 延迟：传播延迟 + 处理延迟 + 队列延迟
        propagation_delay = dist / 300000.0  # m / (m/ms)，即光速约3e8 m/s
        processing_delay = np.random.uniform(1, 5)
        if self.config['explicit_queue_events']:
            queue_delay = 0.0
        elif self.enable_queue_dynamics and self.node_queue is not None:
            queue_length = float(self.node_queue[node_j])
            queue_delay = queue_length * self.queue_alpha + np.random.exponential(1.0)
        else:
            queue_delay = np.random.exponential(3)
        delay = propagation_delay + processing_delay + queue_delay
        
        # 带宽：链路质量越好，带宽越高
        bandwidth = 10 * (1 - dist / self.comm_range) * (1 - packet_loss)
        
        return LinkQuality(rssi, snr, packet_loss, delay, bandwidth)

    def _update_queues(self, selected_node: Optional[int] = None, elapsed_ms: float = 0.0):
        """Fluid service then Poisson arrivals over elapsed time; enqueue at arrival.

        Rates are packets per queue_reference_ms. This is a discrete-event
        approximation, not a packet-level MAC service simulator.
        """
        if self.node_queue is None or not self.enable_queue_dynamics:
            return

        reference_ms = float(self.config['queue_reference_ms'])
        if reference_ms <= 0:
            raise ValueError('queue_reference_ms must be positive')
        scale = max(0.0, float(elapsed_ms)) / reference_ms

        # 1) 服务出队
        self.node_queue = np.maximum(0.0, self.node_queue - self.node_service_rates * scale)

        # 2) 背景业务到达(泊松过程)
        bg_arrivals = np.random.poisson(self.queue_bg_arrival_rate * scale, self.num_nodes).astype(np.float32) if scale > 0 else 0.0
        self.node_queue += bg_arrivals

        # 3) 当前动作选中的下一跳会接收1个新包
        if selected_node is not None:
            self.node_queue[selected_node] += 1.0

        # 4) 裁剪到上限
        self.node_queue = np.clip(self.node_queue, 0.0, self.queue_max)
        self._deterministic_link_cache.clear()
        self._deterministic_neighbors_cache.clear()
    
    def _get_neighbors(self) -> List[Tuple[int, LinkQuality]]:
        """获取邻居节点及链路质量"""
        neighbors = []

        if self._connectivity_mask is None:
            self._refresh_topology_cache()
        
        for i in np.flatnonzero(self._connectivity_mask[self.current_node]).tolist():
            link_quality = self._calculate_link_quality(self.current_node, i)
            neighbors.append((i, link_quality))
        
        # 按链路质量排序（质量好的在前）
        neighbors.sort(key=lambda x: x[1].get_score(), reverse=True)
        selected = neighbors[:self.max_neighbors]
        if (
            self.config.get('always_include_destination_neighbor', False)
            and self.max_neighbors > 0
            and len(neighbors) > self.max_neighbors
            and all(nid != self.destination for nid, _ in selected)
        ):
            dest_entry = next((item for item in neighbors[self.max_neighbors:] if item[0] == self.destination), None)
            if dest_entry is not None:
                selected = selected[:-1] + [dest_entry]
        return selected
    
    def get_action_mask(self) -> List[int]:
        """获取动作掩码
        
        规则：
        1) 先标记“邻居存在”
        2) 若启用 recent-visit 硬掩码，则临时禁用最近 cooldown 步内访问过的邻居
        3) 若禁用后没有可选动作，则回退到“全邻居可选”（避免死锁）
        
        注：
        - 访问衰减进入图节点特征；当前GNN select_action不另减显式软惩罚
        - 这里的硬掩码只用于抑制短周期来回震荡
        """
        neighbors = self._get_neighbors()
        # 缓存本次决策看到的邻居列表，供 step() 使用同一动作索引映射
        self._cached_action_neighbors = list(neighbors)
        return self._neighbor_action_mask(neighbors)

    def _neighbor_action_mask(self, neighbors) -> List[int]:
        """Apply shared feasibility and recent-visit masks to vector and graph observations."""
        mask = [0] * self.max_neighbors
        
        # 1) 邻居存在则可选
        for i in range(len(neighbors)):
            mask[i] = 1

        # 1b) 当前跳时限可行性门控（确定性准入迁移）：
        # 过滤已知单跳服务耗时（+ 本地已知接收端忙等待）大于剩余预算的动作。
        # 若至少存在一个可行动作，后续过滤与回退均限定在可行子集内；
        # 若所有物理邻居均不可行，保留物理邻居避免人工空候选队首阻塞。
        if self.config.get('enforce_hop_deadline_feasibility', False) and neighbors:
            remaining_budget = max(0.0, float(self.deadline - self.accumulated_delay))
            feasible = [0] * self.max_neighbors
            for i, (nid, link) in enumerate(neighbors):
                hop_cost = float(link.delay + self._transmission_delay_ms(link))
                rx_busy = (
                    float(self.node_busy_remaining_ms[nid])
                    if (self.config.get('enable_local_load_features', False) and self.node_busy_remaining_ms is not None)
                    else 0.0
                )
                if hop_cost + rx_busy <= remaining_budget + 1e-9:
                    feasible[i] = 1
            if sum(feasible) > 0:
                mask = feasible

        if self.config['prefer_unvisited'] and any(mask[i] and nid not in self.visited for i, (nid, _) in enumerate(neighbors)):
            for i, (nid, _) in enumerate(neighbors):
                if mask[i]:
                    mask[i] = int(nid not in self.visited)
        base_mask = list(mask)

        # 2) 最近访问硬掩码（可配置）
        if self.enable_recent_visit_hard_mask:
            for i, (neighbor_id, _) in enumerate(neighbors):
                if mask[i] and neighbor_id in self.visited_times:
                    step_diff = self.step_count - self.visited_times[neighbor_id]
                    if step_diff <= self.recent_visit_cooldown_steps:
                        mask[i] = 0

            # 3) 回退：若全部被禁用，恢复为可行基集（不回退到已知必超时动作）
            if sum(mask) == 0:
                mask = base_mask
        
        return mask
    
    def get_visited_decay_penalty(self, node_id: int, current_step: int) -> float:
        """计算节点的时间衰减访问惩罚
        
        公式：penalty(i) = exp(-(current_step - last_visit_step) / τ)
        
        参数：
            node_id: 目标节点编号
            current_step: 当前 step 数
        
        返回值：
            惩罚项(0~1)，新节点=0，最近访问=1，衰减至0
        
        解释：
            - 未访问过的节点：不在 visited_times 中 → 返回 0（无惩罚）
            - 最近刚访问过：step_diff ≈ 0 → exp(0) = 1（最大惩罚）
            - 距离上次访问已很久：step_diff >> τ → exp(-∞) ≈ 0（无惩罚，节点可重用）
        """
        if node_id not in self.visited_times:
            # 未访问过，无惩罚
            return 0.0
        
        last_visit_step = self.visited_times[node_id]
        step_diff = current_step - last_visit_step
        
        # 时间衰减：exp(-(t-t_last) / τ)
        # τ 越小，衰减越快（5 步后衰减到 1/e ≈ 0.368）
        penalty = np.exp(-step_diff / self.visited_decay_tau)
        
        return float(penalty)
    
    def _get_state(self) -> np.ndarray:
        """
        获取状态向量
          维度：2(自身位置) + 2(自身速度) + 2(目标位置) + 1(剩余时间比例) + 1(当前节点队列) +
              max_neighbors*(2位置+2速度+5链路质量+1邻居队列)
        """
        state = []
        
        # 自身信息 (归一化)
        max_speed = self.config['node_speed_range'][1]  # 获取最大速度（修正：改为动态获取）
        my_pos = self.node_positions[self.current_node] / self.area_size
        my_vel = self.node_velocities[self.current_node] / max_speed
        state.extend(my_pos)
        state.extend(my_vel)
        
        # 目标信息
        dest_pos = self.node_positions[self.destination] / self.area_size
        state.extend(dest_pos)
        
        # 时间信息
        time_ratio = self.accumulated_delay / self.deadline
        state.append(time_ratio)

        # 当前节点队列信息
        current_queue_norm = float(self.node_queue[self.current_node]) / self.queue_state_norm
        state.append(np.clip(current_queue_norm, 0.0, 1.0))
        
        # 邻居信息
        neighbors = self._get_neighbors()
        current_dist_to_dest = self._get_distance(self.current_node, self.destination)
        for i in range(self.max_neighbors):
            if i < len(neighbors):
                neighbor_id, link_quality = neighbors[i]
                routing_features = self._get_candidate_routing_features(
                    self.current_node,
                    neighbor_id,
                    link_quality=self._estimate_link_quality_deterministic(self.current_node, neighbor_id)
                )
                
                # 相对位置
                rel_pos = (self.node_positions[neighbor_id] - 
                          self.node_positions[self.current_node]) / self.area_size
                state.extend(rel_pos)
                
                # 相对速度
                rel_vel = (self.node_velocities[neighbor_id] - 
                          self.node_velocities[self.current_node]) / max_speed
                state.extend(rel_vel)
                
                # 链路质量 (5维)
                state.append((link_quality.rssi + 100) / 70)
                state.append(link_quality.snr / 40)
                state.append(1 - link_quality.packet_loss)
                state.append(1 / (1 + link_quality.delay / 100))
                state.append(link_quality.bandwidth / 10)

                # 邻居队列长度(归一化)
                neighbor_queue_norm = float(self.node_queue[neighbor_id]) / self.queue_state_norm
                state.append(np.clip(neighbor_queue_norm, 0.0, 1.0))

                # 两跳前瞻与时限敏感特征（关键改造）
                state.append(routing_features['progress_score'])
                state.append(routing_features['forward_options_ratio'])
                state.append(routing_features['best_two_hop_progress'])
                state.append(routing_features['best_forward_quality'])
                state.append(routing_features['slack_score'])
            else:
                # 填充0
                state.extend([0.0] * self.neighbor_feature_dim)
        
        return np.array(state, dtype=np.float32)
    
    def step(self, action_idx: int, return_state: bool = True,
             packet_size_bits: Optional[int] = None) -> Tuple[Optional[np.ndarray], float, bool, Dict]:
        """Forward the bound packet to one next hop.

        The old two-argument interface remains valid.  When a packet size is
        available, serialization delay is added to the hop delay and the
        topology clock is advanced by the actual elapsed communication time.
        """
        self.step_count += 1

        def _format_step_result(reward_value: float, done_value: bool, info_value: Dict):
            if done_value and self.config['reward_mode'] == 'deadline':
                reward_value = 100.0 if info_value['reason'] == 'success' else -100.0
            obs_value = self._get_state() if return_state else None
            return obs_value, reward_value, done_value, info_value

        def failed(reason, elapsed_ms=0.0, attempted=False):
            self.accumulated_delay += elapsed_ms
            self._advance_simulation_time(elapsed_ms)
            if self.current_packet is not None:
                self.current_packet.mark_dropped(reason)
            return _format_step_result(-5.0, True, {
                'reason': reason, 'delay': self.accumulated_delay,
                'hops': self.hop_count, 'link_quality': 0.0,
                'simulation_time_ms': self.simulation_time_ms,
                'attempted_transmission': attempted,
            })

        if self.config['strict_deadline'] and self.accumulated_delay >= self.deadline:
            return failed('timeout')
        
        # 重要：必须先基于“当前拓扑”执行动作。
        # 否则会与 get_action_mask()/select_action() 时看到的邻居列表不一致，
        # 出现“选了A动作却走到B节点”或动作被误判无效的问题。
        # 拓扑更新放到本步末尾，供下一步决策使用。
        # 更新队列背景动态（不含当前转发包）
        
        # 优先使用 get_action_mask() 缓存的邻居，保证动作索引语义一致
        neighbors = self._cached_action_neighbors if self._cached_action_neighbors is not None else self._get_neighbors()
        self._cached_action_neighbors = None
        current_mask = [1] * len(neighbors) + [0] * (self.max_neighbors - len(neighbors))
        
        def wait_result(reason):
            if self.config['strict_deadline'] and self.no_neighbor_wait_ms >= self.deadline - self.accumulated_delay:
                return failed('timeout', max(0.0, self.deadline - self.accumulated_delay))
            self.accumulated_delay += self.no_neighbor_wait_ms
            self._advance_simulation_time(self.no_neighbor_wait_ms)
            done = False
            if self.accumulated_delay > self.deadline:
                reason, done = 'timeout', True
            elif self.step_count >= self.max_steps:
                reason, done = 'max_steps', True
            if done and self.current_packet is not None:
                self.current_packet.mark_dropped(reason)
            return _format_step_result(-5.0 if reason == 'invalid_action' else -2.0, done, {
                'reason': reason, 'delay': self.accumulated_delay,
                'hops': self.hop_count, 'link_quality': 0.0,
                'simulation_time_ms': self.simulation_time_ms,
            })

        # 【改进】改为软处理：即使没有邻居，也允许Agent通过时间衰减重新访问旧节点
        # 死胡同检测变为：没有任何邻居(包括拓扑失连)
        if sum(current_mask) == 0:
            # 场景1: 完全没有邻居 - 这是真正的死胡同(拓扑断连)
            # 但仍然给Agent机会通过时间衰减恢复邻居
            # 如果step_count很多还是死胡同，才真正终止
            return wait_result('no_neighbors')
        
        # 【改进】无效动作的处理：如果选择了不存在的邻居(掩码=0)
        # 这通常不应该发生，因为Agent应该通过 select_action 中的掩码正确选择
        if not isinstance(action_idx, (int, np.integer)) or not 0 <= action_idx < len(neighbors):
            return wait_result('invalid_action')
        
        # 获取下一跳
        next_node, link_quality = neighbors[action_idx]
        
        # 数据包单跳时延 = 原有链路时延 + 包序列化发送时延。
        transmission_delay = self._transmission_delay_ms(link_quality, packet_size_bits)
        hop_delay = float(link_quality.delay + transmission_delay)
        if self.config['strict_deadline'] and hop_delay > self.deadline - self.accumulated_delay:
            return failed('timeout', max(0.0, self.deadline - self.accumulated_delay), attempted=True)
        if self.config['sample_link_loss'] and np.random.random() < float(link_quality.packet_loss):
            return failed('link_loss', hop_delay, attempted=True)
        effective_link_quality = LinkQuality(
            rssi=link_quality.rssi,
            snr=link_quality.snr,
            packet_loss=link_quality.packet_loss,
            delay=hop_delay,
            bandwidth=link_quality.bandwidth,
        )

        # 计算奖励时使用包含发送时延的有效链路时延。
        reward = self._calculate_reward(next_node, effective_link_quality)
        
        # 更新状态
        self.accumulated_delay += hop_delay
        self.hop_count += 1
        self.visited.add(next_node)
        self.visited_times[next_node] = self.step_count  # 记录访问时刻
        self.current_node = next_node
        if self.current_packet is not None and hasattr(self.current_packet, 'forward_to'):
            self.current_packet.forward_to(next_node)
        
        # 判断终止
        done = False
        info = {}
        
        if self.current_node == self.destination:
            # 到达目标
            if self.accumulated_delay <= self.deadline:
                reward += 20  # 在时限内到达
                info['reason'] = 'success'
                if self.current_packet is not None and hasattr(self.current_packet, 'mark_delivered'):
                    self.current_packet.mark_delivered(self.simulation_time_ms + hop_delay)
            else:
                reward += 10   # 超时但到达
                info['reason'] = 'timeout_success'
                if self.current_packet is not None and hasattr(self.current_packet, 'mark_dropped'):
                    self.current_packet.mark_dropped('DEADLINE_MISS')
            done = True
            
        elif self.accumulated_delay > self.deadline:
            # 超时失败
            reward -= 5.0
            done = True
            info['reason'] = 'timeout'
            if self.current_packet is not None and hasattr(self.current_packet, 'mark_dropped'):
                self.current_packet.mark_dropped('DEADLINE_MISS')
            
        elif self.step_count >= self.max_steps:
            # 步数超限
            reward -= 5.0
            done = True
            info['reason'] = 'max_steps'
            if self.current_packet is not None and hasattr(self.current_packet, 'mark_dropped'):
                self.current_packet.mark_dropped('MAX_HOPS')
        
        info.update({
            'delay': self.accumulated_delay,
            'hops': self.hop_count,
            'link_quality': link_quality.get_score(),
            'transmission_delay': transmission_delay,
            'propagation_processing_queue_delay': float(link_quality.delay),
            'simulation_time_ms': self.simulation_time_ms + hop_delay,
            'packet_size_bits': int(packet_size_bits or self.current_packet_size_bits),
            'next_node_queue': float(self.node_queue[next_node]),
            'attempted_transmission': True,
        })

        # 在动作完成后按真实通信耗时推进拓扑，而不是固定推进1秒。
        self._advance_simulation_time(hop_delay)
        self._update_queues(selected_node=next_node)  # 到达时仅入队，不重复服务/背景到达
        
        return _format_step_result(reward, done, info)
    
    def _calculate_reward(self, next_node: int, link_quality: LinkQuality) -> float:
        """计算奖励函数：以按时送达为核心，兼顾链路质量、稳定性与前瞻可达性"""
        reward = 0.0

        dist_old = self._get_distance(self.current_node, self.destination)
        dist_new = self._get_distance(next_node, self.destination)
        progress = np.clip((dist_old - dist_new) / max(self.comm_range, 1e-6), -1.0, 1.0)
        mode = self.config['reward_mode']
        if mode in ('progress', 'deadline'):
            # Single-factor ablation: eliminate positive rewards for merely
            # visiting high-quality nodes; keep progress and actual hop cost.
            reward = 10.0 * progress - 1.0 - 5.0 * link_quality.delay / self.deadline
            if mode == 'progress' and next_node == self.destination:
                reward += 140.0 if self.accumulated_delay + link_quality.delay <= self.deadline else -20.0
            return float(reward)
        if mode != 'original':
            raise ValueError(f'Unknown reward_mode: {mode}')

        current_remaining_delay = self._estimate_remaining_delay(self.current_node)
        next_remaining_delay = self._estimate_remaining_delay(next_node, exclude_node=self.current_node)
        current_slack = self.deadline - (self.accumulated_delay + current_remaining_delay)
        next_slack = self.deadline - (self.accumulated_delay + link_quality.delay + next_remaining_delay)
        slack_improvement = np.clip((next_slack - current_slack) / self.deadline, -1.0, 1.0)

        routing_features = self._get_candidate_routing_features(self.current_node, next_node, link_quality)
        next_queue_norm = float(self.node_queue[next_node]) / self.queue_state_norm

        # 1) 最核心：奖励能够提升按时送达余量的动作
        reward += 14.0 * slack_improvement

        # 2) 仍保留距离推进，但只作为辅助，不让模型退化成纯贪婪
        reward += 1.5 * progress

        # 3) 高质量、稳定链路值得偏好
        reward += 2.0 * link_quality.get_score()
        reward += 1.5 * routing_features['stability_score']

        # 4) 前瞻可达性：鼓励选择“后面还有路”的邻居，而不是只看眼前最近
        reward += 3.0 * routing_features['forward_options_ratio']
        reward += 2.5 * routing_features['best_two_hop_progress']
        reward += 1.5 * routing_features['best_forward_quality']

        # 5) 拥塞与时延惩罚
        reward -= 2.5 * (link_quality.delay / self.deadline)
        reward -= 1.5 * np.clip(next_queue_norm, 0.0, 1.0)
        reward -= 0.05

        # 6) 对明显会超时的下一跳给强惩罚
        if next_slack < 0:
            reward -= 12.0 * min(abs(next_slack) / self.deadline + 0.5, 2.0)

        # 7) 没有后继邻居的节点通常是陷阱
        if routing_features['forward_options_ratio'] == 0.0 and next_node != self.destination:
            reward -= 8.0

        # 8) 回访惩罚，防回环
        revisit_penalty = self.get_visited_decay_penalty(next_node, self.step_count)
        reward -= 3.0 * revisit_penalty

        # 9) 终点奖励与剩余时限挂钩，真正优化“准时到达”
        if next_node == self.destination:
            final_delay = self.accumulated_delay + link_quality.delay
            final_slack_ratio = (self.deadline - final_delay) / self.deadline
            reward += 100.0
            reward += 40.0 * np.clip(final_slack_ratio, -1.0, 1.0)

            if final_delay <= self.deadline:
                reward += 40.0
            else:
                reward -= 15.0

        return float(reward)
    
    def get_state_dim(self) -> int:
        """获取状态空间维度"""
        return 8 + self.max_neighbors * self.neighbor_feature_dim
    
    def get_action_dim(self) -> int:
        """获取动作空间维度"""
        return self.max_neighbors

    def get_topology_stats(self) -> Dict[str, float]:
        """返回累计拓扑初始化统计。"""
        return {
            'total_resets': float(self.topology_stats['total_resets']),
            'total_init_attempts': float(self.topology_stats['total_init_attempts']),
            'total_single_shot_connected': float(self.topology_stats['total_single_shot_connected']),
            'total_retry_connected': float(self.topology_stats['total_retry_connected']),
            'total_fallback_invocations': float(self.topology_stats['total_fallback_invocations']),
            'total_fallback_compact_invocations': float(self.topology_stats['total_fallback_compact_invocations']),
        }

    def get_snapshot(self) -> Dict:
        """获取环境快照，用于多路径分支搜索时的状态回滚。"""
        return {
            'service_class': self.service_class,
            'deadline': float(self.deadline),
            'require_connected_topology': bool(self.require_connected_topology),
            'enable_connected_topology_fallback': bool(self.enable_connected_topology_fallback),
            'current_node': self.current_node,
            'visited': set(self.visited),
            'source': int(self.source),
            'destination': int(self.destination),
            'visited_times': dict(self.visited_times),
            'step_count': int(self.step_count),
            'accumulated_delay': float(self.accumulated_delay),
            'simulation_time_ms': float(self.simulation_time_ms),
            'current_packet_id': self.current_packet_id,
            'current_packet': copy.deepcopy(self.current_packet),
            'current_packet_size_bits': int(self.current_packet_size_bits),
            'hop_count': int(self.hop_count),
            'topology_stats': dict(self.topology_stats),
            'last_topology_init_info': dict(self.last_topology_init_info),
            'node_positions': None if self.node_positions is None else self.node_positions.copy(),
            'node_velocities': None if self.node_velocities is None else self.node_velocities.copy(),
            'node_speeds': None if self.node_speeds is None else self.node_speeds.copy(),
            'node_queue': None if self.node_queue is None else self.node_queue.copy(),
            'node_service_rates': None if self.node_service_rates is None else self.node_service_rates.copy(),
            'node_busy_remaining_ms': None if self.node_busy_remaining_ms is None else self.node_busy_remaining_ms.copy(),
            'link_quality_cache': copy.deepcopy(self.link_quality_cache),
            '_cached_action_neighbors': copy.deepcopy(self._cached_action_neighbors),
            '_distance_matrix': None if self._distance_matrix is None else self._distance_matrix.copy(),
            '_connectivity_mask': None if self._connectivity_mask is None else self._connectivity_mask.copy(),
            '_deterministic_link_cache': copy.deepcopy(self._deterministic_link_cache),
            '_deterministic_neighbors_cache': copy.deepcopy(self._deterministic_neighbors_cache),
            'py_random_state': random.getstate(),
            'np_random_state': np.random.get_state(),
        }

    def load_snapshot(self, snapshot: Dict):
        """恢复环境快照，用于多路径分支搜索时回到指定状态。"""
        self.service_class = snapshot['service_class']
        self.deadline = float(snapshot['deadline'])
        self.require_connected_topology = bool(snapshot.get('require_connected_topology', self.require_connected_topology))
        self.enable_connected_topology_fallback = bool(snapshot.get('enable_connected_topology_fallback', self.enable_connected_topology_fallback))
        self.config['require_connected_topology'] = self.require_connected_topology
        self.config['enable_connected_topology_fallback'] = self.enable_connected_topology_fallback
        self.current_node = snapshot['current_node']
        self.source = int(snapshot.get('source', self.source))
        self.destination = int(snapshot.get('destination', self.destination))
        self.visited = set(snapshot['visited'])
        self.visited_times = dict(snapshot['visited_times'])
        self.step_count = int(snapshot['step_count'])
        self.accumulated_delay = float(snapshot['accumulated_delay'])
        self.simulation_time_ms = float(snapshot.get('simulation_time_ms', self.accumulated_delay))
        self.current_packet_id = snapshot.get('current_packet_id')
        self.current_packet = copy.deepcopy(snapshot.get('current_packet'))
        self.current_packet_size_bits = int(snapshot.get('current_packet_size_bits', self.default_packet_size_bits))
        self.hop_count = int(snapshot['hop_count'])
        self.topology_stats = dict(snapshot.get('topology_stats', self.topology_stats))
        self.last_topology_init_info = dict(snapshot.get('last_topology_init_info', self.last_topology_init_info))

        self.node_positions = None if snapshot['node_positions'] is None else snapshot['node_positions'].copy()
        self.node_velocities = None if snapshot['node_velocities'] is None else snapshot['node_velocities'].copy()
        self.node_speeds = None if snapshot['node_speeds'] is None else snapshot['node_speeds'].copy()
        self.node_queue = None if snapshot['node_queue'] is None else snapshot['node_queue'].copy()
        self.node_service_rates = None if snapshot['node_service_rates'] is None else snapshot['node_service_rates'].copy()
        busy_snap = snapshot.get('node_busy_remaining_ms')
        self.node_busy_remaining_ms = (
            np.zeros(self.num_nodes, dtype=np.float32) if busy_snap is None else busy_snap.copy()
        )

        self.link_quality_cache = copy.deepcopy(snapshot['link_quality_cache'])
        self._cached_action_neighbors = copy.deepcopy(snapshot['_cached_action_neighbors'])
        self._distance_matrix = None if snapshot['_distance_matrix'] is None else snapshot['_distance_matrix'].copy()
        self._connectivity_mask = None if snapshot['_connectivity_mask'] is None else snapshot['_connectivity_mask'].copy()
        self._deterministic_link_cache = copy.deepcopy(snapshot['_deterministic_link_cache'])
        self._deterministic_neighbors_cache = copy.deepcopy(snapshot['_deterministic_neighbors_cache'])

        random.setstate(snapshot['py_random_state'])
        np.random.set_state(snapshot['np_random_state'])
