"""
================================================================================
文件名: ddqn_per_agent.py
文件作用: 实现强化学习智能体(Double DQN + Dueling + PER)
================================================================================

【核心功能】
1. 使用优先经验回放(PER)池存储训练数据
2. 实现Dueling DQN网络架构(分离价值和优势函数)
3. 实现Double DQN算法(解决Q值过估计)
4. 支持动作掩码(只选择有效邻居)
5. 支持模型保存和加载

【主要类】
- SumTree: 二叉树数据结构，实现O(log n)优先级采样
- PrioritizedReplayMemory: 优先经验回放池
- DuelingDQN: Dueling网络架构(V流 + A流)
- DoubleDQNAgent: 完整的智能体，包含select_action、optimize_model等方法

【算法原理】
1. Double DQN: 分离"选择动作"和"评估价值"的网络，减少Q值过估计
2. Dueling: 分离状态价值V(s)和优势函数A(s,a)，加快收敛
3. PER: 重点学习"难的样本"(TD-error大的)，提高采样效率

【数据流程】
状态 → select_action(选动作) → 存储经验 → optimize_model(学习) → 更新网络参数
================================================================================
"""
import random                                    # Python随机模块
import math                                      # 数学函数(用于epsilon衰减)
from collections import namedtuple              # 轻量级数据类
import numpy as np                               # NumPy数值计算

import torch                                     # PyTorch深度学习框架
import torch.nn as nn                            # PyTorch神经网络模块
import torch.optim as optim                      # PyTorch优化器
import torch.nn.functional as F                  # PyTorch函数接口


# ================================================================================
# 【模块1】Sum Tree数据结构 - 实现O(log n)的优先级采样
# ================================================================================
class SumTree:
    """
    Sum Tree(求和树) - 一种二叉树数据结构
    
    用途: 实现高效的按优先级采样
    
    原理:
    - 树的叶子节点存储样本的优先级值
    - 非叶子节点存储其子树的优先级和
    - 根节点存储所有优先级的总和
    - 采样时: 从总和中随机选一个值，然后二分查找到对应叶子
    
    复杂度: O(log n)，比均匀采样的O(1)稍慢，但使用PER算法必要
    
    结构示例 (capacity=4):
              (总和)
             /      \
          (和)       (和)
         /    \     /    \
       p1    p2   p3    p4   ← 4个叶子节点(样本优先级)
    """
    def __init__(self, capacity):
        """
        初始化Sum Tree
        
        参数:
            capacity: int，最多能存多少个样本(e.g., 50000)
        
        树结构:
            总节点数 = 2 * capacity - 1
            前capacity-1个节点是内部节点，后capacity个节点是叶子
        """
        self.capacity = capacity                         # 样本容量
        self.tree = np.zeros(2 * capacity - 1)          # 树的所有节点的优先级值
        self.data = np.zeros(capacity, dtype=object)    # 存储实际的样本数据(Transition)
        self.write = 0                                  # 写指针，指向下一个要写的位置
        self.n_entries = 0                              # 当前树中的样本数
    
    def _propagate(self, idx, change):
        """
        【递归方法】向上传播优先级变化
        
        功能: 当一个节点的优先级改变时，向上更新所有祖先节点
        参数:
            idx: 改变的节点索引
            change: 优先级的变化量(delta)
        
        执行:
            1. 计算父节点索引: (idx - 1) // 2
            2. 更新父节点值
            3. 递归向上传播(直到根节点)
        """
        parent = (idx - 1) // 2                         # 二叉树父节点公式
        self.tree[parent] += change                     # 父节点值增加delta
        if parent != 0:                                 # 不是根节点则继续向上
            self._propagate(parent, change)             # 递归调用
    
    def _retrieve(self, idx, s):
        """
        【递归方法】二分查找，找到累积优先级为s的叶子节点
        
        功能: 从节点idx开始，找到满足条件的叶子节点
        参数:
            idx: 当前节点索引
            s: 目标的累积优先级值
        
        执行:
            1. 计算左右子节点索引
            2. 若左子节点优先级≥s，则在左子树中查找
            3. 否则在右子树中查找，但s要减去左子树的和
            4. 到达叶子节点(无子节点)时返回
        """
        left = 2 * idx + 1                              # 左子节点 = 2*idx + 1
        right = left + 1                                # 右子节点 = 2*idx + 2
        
        if left >= len(self.tree):                      # 没有左子节点 = 当前是叶子
            return idx                                  # 返回当前节点(叶子)
        
        if s <= self.tree[left]:                        # 目标值在左子树
            return self._retrieve(left, s)              # 递归在左子树查找
        else:                                           # 目标值在右子树
            return self._retrieve(right, s - self.tree[left])  # 递归在右子树查找
            # 右子树的s值 = 原s - 左子树总和 (因为要从左子树末尾开始计数)
    
    def total(self):
        """返回根节点的值，即所有优先级的总和"""
        return self.tree[0]
    
    def add(self, priority, data):
        """
        【添加样本】将一个新样本加入树
        
        参数:
            priority: float，样本的优先级(通常是TD-error)
            data: Transition对象，要存储的经验数据
        
        执行流程:
            1. 计算叶子节点的数组索引
            2. 存储样本数据
            3. 更新该叶子节点的优先级(自动向上传播)
            4. 更新写指针(循环覆盖旧样本)
            5. 更新样本计数
        """
        idx = self.write + self.capacity - 1            # 叶子节点在tree数组中的位置
                                                        # (前capacity-1个是内部节点)
        self.data[self.write] = data                    # 在data数组中存储样本
        self.update(idx, priority)                      # 更新优先级(会自动传播)
        
        self.write += 1                                 # 写指针向前移动
        if self.write >= self.capacity:                 # 写指针到末尾则回到开头(循环)
            self.write = 0
        
        if self.n_entries < self.capacity:              # 还没填满容量
            self.n_entries += 1                         # 样本数加1
    
    def update(self, idx, priority):
        """
        【更新优先级】改变一个节点的优先级，并向上传播
        
        参数:
            idx: 节点的数组索引
            priority: 新的优先级值
        
        执行:
            1. 计算优先级的变化量
            2. 更新该节点的优先级
            3. 调用_propagate向上传播变化
        """
        change = priority - self.tree[idx]              # 计算变化量
        self.tree[idx] = priority                       # 更新节点值
        self._propagate(idx, change)                    # 向上传播
    
    def get(self, s):
        """
        【采样】根据累积优先级值s，返回对应的叶子节点
        
        参数:
            s: float，从0到total()之间的随机数
        
        返回值:
            元组(idx, priority, data):
            - idx: 叶子节点在tree中的索引
            - priority: 该节点的优先级值
            - data: 该节点存储的样本数据(Transition)
        
        执行:
            1. 二分查找找到对应的叶子节点
            2. 计算该叶子在data数组中的位置
            3. 返回索引、优先级、数据三元组
        """
        idx = self._retrieve(0, s)                      # 从根节点开始二分查找
        data_idx = idx - self.capacity + 1              # 转换为data数组的索引
        return (idx, self.tree[idx], self.data[data_idx])  # 返回三元组


class PrioritizedReplayMemory:
    """
    优先经验回放池 - 基于Sum Tree的高效采样存储器
    
    核心思想:
    - 普通经验回放: 均匀随机采样 → 所有样本等权
    - 优先经验回放: 按优先级采样 → 难的样本(TD-error大)更可能被学习
    
    优先级定义:
    priority = |TD-error| ^ alpha + epsilon
    其中 TD-error = |当前Q值 - 目标Q值|
    """
    epsilon = 0.01              # 小常数，防止优先级为0(会导致永久无法采样)
    alpha = 0.6                 # 优先级的幂次，控制优先级的影响程度
                                # alpha=0: 退化为均匀采样
                                # alpha=1: 完全按优先级采样(无随机性)
    beta = 0.4                  # 重要性采样权重起始值(防止采样偏差)
    beta_increment = 0.001      # beta每次采样增加量(逐渐趋向1)
    abs_err_upper = 1.0         # TD-error的上界(防止异常值)
    
    def __init__(self, capacity):
        """
        初始化优先经验回放池
        
        参数:
            capacity: int，最多能存多少个经验(e.g., 50000)
        """
        self.tree = SumTree(capacity)                   # 创建Sum Tree用于采样
        self.capacity = capacity                        # 记录容量
    
    def push(self, transition):
        """
        【添加经验】将一个新经验加入回放池
        
        工作流程:
            1. 查找当前所有样本中最大的优先级
            2. 新样本赋予最大优先级(确保新样本至少被学过一次)
            3. 加入Sum Tree
        
        参数:
            transition: Transition对象，包含(state, action, next_state, reward)
        """
        # 【步骤1】从tree的叶子部分(最后capacity个元素)中找最大优先级
        # tree的前capacity-1个是内部节点，后capacity个是叶子(存优先级)
        max_priority = np.max(self.tree.tree[-self.tree.capacity:])
        
        # 【步骤2】如果还没有任何样本(max_priority=0)，则用abs_err_upper作为初始优先级
        if max_priority == 0:
            max_priority = self.abs_err_upper           # 设为1.0
        
        # 【步骤3】将新样本加入树，初始优先级=最大优先级
        # 这确保新样本会被优先采样(因为它重要性未知，宁可高估)
        self.tree.add(max_priority, transition)
    
    def sample(self, batch_size):
        """
        【按优先级采样】从回放池中采样一个批次
        
        工作流程:
            1. 将总优先级分成batch_size段
            2. 每段内随机采样一个样本(保证多样性+尊重优先级)
            3. 计算重要性采样权重(IS weights，用于纠正采样偏差)
        
        参数:
            batch_size: int，每批采样多少个样本(e.g., 64)
        
        返回值:
            (batch, idxs, is_weights)
            - batch: 样本数据列表
            - idxs: 样本在tree中的索引(用于后续更新优先级)
            - is_weights: 重要性采样权重(作为损失函数的权重)
        """
        # 【初始化】创建三个空列表，用来存放本次采样的数据
        batch = []                                      # 存样本数据
        idxs = []                                       # 存样本索引
        priorities = []                                 # 存样本优先级
        
        # 【步骤1】计算分段大小
        # 总优先级 / 批大小 = 每段的优先级范围
        # 例如：总优先级1000，batch_size=64 → 每段约15.6
        segment = self.tree.total() / batch_size
        
        # 【步骤2】beta递增(重要性采样的指数递增)
        # beta从0.4开始，每次采样增加0.001，最终趋向1.0
        # 当beta=1时，完全纠正采样偏差；beta=0时，不纠正
        self.beta = np.min([1., self.beta + self.beta_increment])
        # np.min确保beta不超过1.0
        
        # 【步骤3】循环采样batch_size个样本
        for i in range(batch_size):                     # 循环64次(batch_size)
            # 计算第i个样本的采样范围
            a = segment * i                             # 范围下界
            b = segment * (i + 1)                       # 范围上界
            # 例如：i=0 → a=0, b=15.6
            #      i=1 → a=15.6, b=31.2
            
            # 在范围[a,b]内均匀随机选一个累积优先级值
            s = random.uniform(a, b)                    # 随机采样
            
            # 从tree中获取对应的样本
            # tree.get(s)返回(叶子索引, 优先级, 样本数据)
            idx, priority, data = self.tree.get(s)
            
            # 将采样结果存入列表
            batch.append(data)                          # 存样本
            idxs.append(idx)                            # 存索引(用于后续更新)
            priorities.append(priority)                 # 存优先级(用于计算权重)
        
        # 【步骤4】计算重要性采样权重(IS weights)
        # 原理：优先采样会引入偏差，需要用权重纠正
        # 权重 = (1 / (N * P(i))) ^ beta
        # 其中 N=样本总数, P(i)=样本i的采样概率
        
        # 计算每个样本被采样的概率
        sampling_probabilities = priorities / self.tree.total()
        # 例如：优先级200/总和1000 → 概率0.2 → 被采样概率20%
        
        # 计算权重：(N * P(i)) ^ (-beta)
        # N * P(i)是该样本被采到的期望次数
        is_weights = np.power(self.tree.n_entries * sampling_probabilities, -self.beta)
        # 当一个样本优先级很高时，采样概率大，权重就小(因为已经学过多次了)
        # 当一个样本优先级很低时，采样概率小，权重就大(补偿未充分学习)
        
        # 【步骤5】归一化权重到[0,1]范围
        is_weights /= is_weights.max()                  # 除以最大权重
        # 这样最高权重变成1.0，其他权重相对较小
        
        # 【步骤6】返回三元组
        return batch, idxs, is_weights
    
    def update_priorities(self, idxs, errors):
        """
        【更新优先级】根据TD-error更新样本的优先级
        
        工作流程:
            1. 遍历每个样本的索引和TD-error
            2. 计算新优先级 = |TD-error|^alpha + epsilon
            3. 在树中更新该优先级
        
        参数:
            idxs: list，样本在tree中的索引
            errors: array，每个样本的TD-error(绝对值)
        
        原理:
            TD-error大的样本说明当前Q值与目标差异大，需要多学
            将TD-error转为优先级，下次采样时优先级大的更容易被采到
        """
        # 遍历索引和error配对(使用zip同时迭代两个列表)
        for idx, error in zip(idxs, errors):
            # 优先级公式：(|error|)^alpha + epsilon
            # alpha=0.6: 优先级=error^0.6，非线性缩放
            # epsilon=0.01: 保证没有样本优先级=0(否则永久无法采样)
            priority = (np.abs(error) + self.epsilon) ** self.alpha
            
            # 更新树中该叶子节点的优先级(会自动向上传播到根)
            self.tree.update(idx, priority)
    
    def __len__(self):
        """
        【获取样本数】返回当前存储的样本数量
        
        返回值:
            int，范围从0到capacity
        """
        return self.tree.n_entries                      # 返回树中的样本数


# ================================================================================
# 【模块2】Dueling DQN网络 - 分离状态价值和优势函数的神经网络
# ================================================================================
class DuelingDQN(nn.Module):
    """
    Dueling DQN 网络架构
    
    核心思想:
    - 传统DQN直接输出Q值: 52维输入 → 全连接 → 5个动作的Q值
    - Dueling DQN分离学习两个东西:
      1. V(s): 状态本身的价值(与动作无关)
      2. A(s,a): 每个动作相对于平均的"优势"
      3. Q(s,a) = V(s) + (A(s,a) - mean(A))
    
    优势:
    - 能更快学到哪些状态本身好/坏
    - 在多个动作价值相似时，学习更稳定
    - 减少方差，收敛更快
    
    架构图:
    状态(52维)
       ↓
    共享层(两层ReLU)
       ↓
      ├→ V流(价值) → V(s) [1维]
      │
      └→ A流(优势) → A(s,a) [5维]
       ↓
    组合: Q = V + (A - mean(A))
    """
    def __init__(self, state_dim, action_dim, hidden_dim=1024):
        """
        初始化Dueling DQN网络
        
        参数:
            state_dim: int，状态维度(52维)
            action_dim: int，动作维度(5个邻居)
            hidden_dim: int，隐藏层宽度(默认256个神经元)
        """
        # 调用父类(nn.Module)的初始化
        super(DuelingDQN, self).__init__()
        
        # ┌─────────────────────────────────────────┐
        # │ 共享特征提取层(两个DQN都经过这层)       │
        # │ 作用：从原始状态中提取有用的特征       │
        # └─────────────────────────────────────────┘
        self.feature = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        # 共享层输出：hidden_dim维特征向量
        
        # ┌─────────────────────────────────────────┐
        # │ 价值流V(s) - 学习状态本身有多好        │
        # │ 输出：1维标量，表示状态的价值           │
        # └─────────────────────────────────────────┘
        self.value_stream = nn.Sequential(
            # 256维 → 128维(降维，减少参数)
            nn.Linear(hidden_dim, hidden_dim // 2),     # hidden_dim // 2 = 256 // 2 = 128
            nn.ReLU(),                                  # 激活
            
            # 128维 → 1维(最终输出状态价值)
            nn.Linear(hidden_dim // 2, 1)               # 输出1个值：V(s)
        )
        # V流的输出：标量V(s)，代表这个状态本身的好坏程度
        
        # ┌─────────────────────────────────────────┐
        # │ 优势流A(s,a) - 学习每个动作的优势      │
        # │ 输出：5维向量，每个维度对应一个动作     │
        # └─────────────────────────────────────────┘
        self.advantage_stream = nn.Sequential(
            # 256维 → 128维
            nn.Linear(hidden_dim, hidden_dim // 2),     # 同样的降维操作
            nn.ReLU(),                                  # 激活
            
            # 128维 → action_dim维(5个动作)
            nn.Linear(hidden_dim // 2, action_dim)      # 输出5个值：A(s,a1), A(s,a2), ...
        )
        # A流的输出：5维向量A(s,a)，表示每个动作相对平均的优势
    
    def forward(self, x):
        """
        前向传播：从状态得到Q值
        
        参数:
            x: Tensor，shape (batch_size, state_dim)，一批状态向量
        
        返回值:
            q_values: Tensor，shape (batch_size, action_dim)，每个状态-动作对的Q值
        
        计算流程:
            1. 状态x经过共享层 → 特征向量f
            2. f经过V流 → 标量V(s)
            3. f经过A流 → 向量A(s,a)
            4. 组合：Q(s,a) = V(s) + A(s,a) - mean(A(s,a))
        """
        # 【步骤1】共享层提取特征
        features = self.feature(x)                      # (batch, 256)
        
        # 【步骤2】V流计算状态价值
        value = self.value_stream(features)             # (batch, 1)
        
        # 【步骤3】A流计算优势函数
        advantage = self.advantage_stream(features)     # (batch, 5)
        
        # 【步骤4】组合V和A得到Q值
        # Q(s,a) = V(s) + (A(s,a) - mean_a(A(s,a)))
        # 减去平均值的目的：稳定学习(避免V和A都很大)
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))
        # dim=1表示在动作维度(第二维)计算平均
        # keepdim=True保持维度，使得(batch,1) + (batch,5)能正确广播
        
        return q_values                                 # (batch, 5)


# ================================================================================
# 【模块3】经验数据类 - 定义一个经验(转移)的结构
# ================================================================================
# 使用namedtuple定义Transition，使代码更清晰
# namedtuple是轻量级的数据类，比class占用内存少，比dict快
Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))
# Transition对象的四个字段：
# - state: 当前状态
# - action: 执行的动作
# - next_state: 下一个状态(done时为None)
# - reward: 获得的奖励


# ================================================================================
# 【模块4】Double DQN 智能体 - 完整的RL智能体
# ================================================================================
class DoubleDQNAgent:
    """
    Double DQN 智能体 - 带优先经验回放和Dueling架构
    
    主要职责:
    1. 维护两个网络(policy_net和target_net)
    2. 实现epsilon-greedy动作选择
    3. 存储和采样经验(支持PER)
    4. 计算损失并更新参数(Double DQN算法)
    5. 定期更新目标网络
    
    核心成员:
    - policy_net: 策略网络，实时更新，用于贪婪策略
    - target_net: 目标网络，更新频率低，用于计算目标Q值
    - memory: 经验回放池
    - optimizer: 优化器(Adam)
    - device: 计算设备(CPU或GPU)
    
    工作流程:
    1. select_action(state) → 选择动作(贪婪或随机)
    2. env.step(action) → 得到奖励和下一状态
    3. store_transition(...) → 存入经验池
    4. optimize_model() → 从经验池采样并学习
    5. update_target_network() → 定期更新目标网络
    """
    
    def __init__(self, state_dim, action_dim, config=None):
        """
        初始化Double DQN智能体
        
        参数:
            state_dim: int，状态维度(52)
            action_dim: int，动作维度(5)
            config: dict，超参数配置(可选)
        
        配置项:
            - gamma: 折扣因子(0.99)
            - lr: 学习率(3e-4)
            - batch_size: 批大小(64)
            - memory_size: 经验池大小(50000)
            - target_update: 目标网络更新频率(10)
            - eps_start/end/decay: epsilon衰减参数
            - hidden_dim: 隐藏层宽度(256)
            - use_per: 是否用PER(True)
            - use_dueling: 是否用Dueling(True)
        """
        # 【步骤1】定义默认超参数
        default_config = {
            'gamma': 0.99,              # 折扣因子：未来奖励的折价系数
                                        # γ=0.99表示10步后的奖励折成现在的0.99^10≈90%
            'lr': 3e-4,                 # 学习率：参数更新的步长(太大会不稳定，太小会慢)
            'batch_size': 64,           # 批大小：每次学习用64个样本
            'memory_size': 50000,       # 经验池大小：最多存50000个经验
            'target_update': 10,        # 目标网络更新频率：每10个episode更新一次
            'eps_start': 1.0,           # 初始探索率：100%随机动作
            'eps_end': 0.01,            # 最终探索率：1%随机动作
            'eps_decay': 2000,          # 衰减速度：2000步衰减到最小
            'hidden_dim': 256,          # 隐藏层宽度：256个神经元
            'use_per': True,            # 是否使用优先经验回放
            'use_dueling': True,        # 是否使用Dueling架构
            'tau': 0.005,               # 【新增】软更新系数，每次更新 0.5%
        }
        
        # 【步骤2】合并自定义config和默认值(自定义优先级更高)
        self.config = {**default_config, **(config or {})}
        
        # 【步骤3】保存状态和动作维度
        self.state_dim = state_dim                      # 52
        self.action_dim = action_dim                    # 5
        
        # 【步骤4】选择计算设备(GPU优先，无GPU则用CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 【步骤5】创建神经网络(选择架构)
        # 根据use_dueling选择网络类型
        network_class = DuelingDQN if self.config['use_dueling'] else SimpleDQN
        
        # 创建策略网络(实时更新)
        self.policy_net = network_class(
            state_dim, 
            action_dim, 
            self.config['hidden_dim']
        ).to(self.device)                              # 移到指定设备(GPU/CPU)
        
        # 创建目标网络(更新频率低)
        self.target_net = network_class(
            state_dim, 
            action_dim, 
            self.config['hidden_dim']
        ).to(self.device)
        
        # 【步骤6】初始化目标网络权重(与policy_net相同)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        # 将policy_net的权重复制到target_net
        
        # 【步骤7】目标网络设为评估模式(不计算梯度)
        self.target_net.eval()                         # eval()关闭dropout和batch norm
        
        # 【步骤8】创建优化器(用Adam算法更新网络参数)
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),              # 只优化policy_net
            lr=self.config['lr']                       # 学习率
        )
        
        # 【步骤9】创建经验回放池(选择PER或普通)
        if self.config['use_per']:
            # 使用优先经验回放
            self.memory = PrioritizedReplayMemory(self.config['memory_size'])
        else:
            # 使用普通均匀采样
            self.memory = SimpleReplayMemory(self.config['memory_size'])
        
        # 【步骤10】初始化训练计数器
        self.steps_done = 0                            # 总步数(用于epsilon衰减)
        self.episode_count = 0                         # episode计数(暂未使用)
    
    def select_action(self, state, action_mask, training=True, env=None, step_count=None):
        """
        【动作选择】根据当前状态选择下一个动作
        
        工作流程:
            1. 计算当前探索率ε(epsilon-greedy)
            2. 以概率ε执行随机动作(探索)，概率1-ε执行最优动作(利用)
            3. 支持动作掩码：只能选择有效的邻居
            4. 【新增】若提供env和step_count，应用时间衰减软惩罚到Q值
        
        参数:
            state: Tensor，当前状态(52维)
            action_mask: list，长度5，表示哪些动作有效(1有效，0无效)
            training: bool，是否在训练模式(True则用ε探索，False则纯贪婪)
            env: EnhancedRoutingEnv，环境对象(可选，用于计算visited衰减惩罚)
            step_count: int，当前step数(可选，配合env使用)
        
        返回值:
            action: Tensor，shape (1,1)，选择的动作索引(0~4)
        
        原理:
            ε-greedy策略：
            - ε = 0.01 + (1.0 - 0.01) * exp(-步数/2000)
            - 前2000步：ε从1.0衰减到0.01(从100%随机到1%随机)
            - 后续步：ε稳定在0.01(保持少量探索)
            
            【新增】时间衰减visited约束(Visited with Decay):
            - 形式：adjusted_Q(i) = Q(i) - λ * visited_penalty(i)
            - visited_penalty(i) = exp(-(t - t_last_i) / τ)
            - 未访问过的节点：penalty=0，Q值不变
            - 最近访问的节点：penalty=1，Q值大幅降低，discourage重复
            - 很久前访问的节点：penalty≈0，Q值恢复，allow复用
        """
        # 【步骤1】根据当前步数计算探索率(epsilon)
        eps_threshold = self.config['eps_end'] + \
                       (self.config['eps_start'] - self.config['eps_end']) * \
                       math.exp(-1. * self.steps_done / self.config['eps_decay'])
        
        # 【步骤2】更新总步数计数器
        self.steps_done += 1
        
        # 【步骤3】将动作掩码转为PyTorch张量
        mask = torch.tensor(action_mask, device=self.device, dtype=torch.bool)
        
        # 【步骤4】判断是否在训练模式+是否满足贪婪条件
        if not training or random.random() > eps_threshold:
            # 贪婪模式：选择调整后Q值最大的动作
            
            # 【改进】评估时关闭Dropout
            if not training:
                self.policy_net.eval()  # 切换到eval模式（Dropout被禁用）
            
            with torch.no_grad():
                # 用policy_net评估所有动作的Q值
                q_values = self.policy_net(state)        # shape: (1, 5)
                
                # 【新增】应用时间衰减visited惩罚到Q值
                if env is not None and step_count is not None:
                    # 优先使用 get_action_mask() 时缓存的邻居列表，
                    # 保证惩罚应用的动作索引与 step() 执行时完全一致
                    neighbors = env._cached_action_neighbors if getattr(env, '_cached_action_neighbors', None) is not None else env._get_neighbors()
                    
                    # 对每个邻居应用衰减惩罚
                    for i, (neighbor_id, _) in enumerate(neighbors):
                        # 计算该邻居的访问衰减惩罚 (0~1)
                        penalty = env.get_visited_decay_penalty(neighbor_id, step_count)
                        
                        # 调整Q值：Q'(i) = Q(i) - λ * penalty
                        # λ 是惩罚强度(默认1.0)，penalty是衰减因子(0~1)
                        q_values[0, i] -= env.visited_decay_lambda * penalty
                
                # 【原有逻辑】将无效动作的Q值设为负无穷
                q_values[0, ~mask] = -float('inf')
                
                # 选择Q值最大的动作
                action = q_values.argmax(dim=1).view(1, 1)
                
                # 【改进】恢复到train模式
                if not training:
                    self.policy_net.train()
                
                return action
        else:
            # 探索模式：在有效动作中随机选择
            valid_indices = torch.nonzero(mask).squeeze(1)
            
            if len(valid_indices) == 0:
                # 极端情况：没有有效动作(死胡同)
                return torch.tensor([[0]], device=self.device, dtype=torch.long)
            
            # 从有效动作中随机选一个
            idx = valid_indices[random.randint(0, len(valid_indices) - 1)]
            return idx.view(1, 1)
    
    def store_transition(self, *args):
        """
        【存储经验】将一次转移(state, action, next_state, reward)存入回放池
        
        参数:
            *args: 可变参数，应为(state, action, next_state, reward)
        
        工作流程:
            1. 将四个参数打包成Transition对象
            2. 放入回放池(PER或普通)
        """
        # 用Transition构造函数创建对象，然后调用memory.push()
        self.memory.push(Transition(*args))             # *args展开并构造Transition
    
    def optimize_model(self):
        """
        【模型优化】从回放池采样并执行一步梯度下降
        
        工作流程:
            1. 检查回放池是否有足够样本
            2. 采样一个批次(支持PER)
            3. 计算policy_net输出的Q值
            4. 计算target_net的目标Q值(Double DQN方式)
            5. 计算损失并反向传播
            6. 更新网络参数
            7. 若用PER则更新优先级
        
        返回值:
            loss: float，这个批次的平均损失，若样本不足返回None
        
        Double DQN的关键点:
            - 普通DQN：target = reward + γ * max_a(target_net(s'))
              问题：同一个网络选和评估，导致Q值过估
            - Double DQN：
              a* = argmax_a(policy_net(s'))  # policy网络选动作
              target = reward + γ * target_net(s', a*)  # target网络评估
              优点：分离选择和评估，减少过估计
        """
        # 【步骤1】检查经验池是否有足够样本
        if len(self.memory) < self.config['batch_size']:
            return None                                 # 样本不足，跳过训练
        
        # 【步骤2】从经验池采样一个批次
        if self.config['use_per']:
            # 使用PER采样
            transitions, idxs, is_weights = self.memory.sample(self.config['batch_size'])
            # transitions: 64个Transition对象的列表
            # idxs: 这些样本在tree中的索引(用于后续更新优先级)
            # is_weights: 重要性采样权重(0~1)
            is_weights = torch.FloatTensor(is_weights).to(self.device)  # 转为张量
        else:
            # 使用普通均匀采样
            transitions = self.memory.sample(self.config['batch_size'])
            is_weights = torch.ones(self.config['batch_size']).to(self.device)  # 全是1
        
        # 【步骤3】解包transitions列表
        # transitions = [Transition(...), Transition(...), ...]
        # zip(*transitions)转置：[(s1,s2,...), (a1,a2,...), ...]
        batch = Transition(*zip(*transitions))
        # 现在batch.state = (state1, state2, ..., state64)
        
        # 【步骤4】识别非终止状态(即next_state不为None的转移)
        # done时next_state=None，这些转移的Q值只包含当前奖励
        non_final_mask = torch.tensor(
            tuple(s is not None for s in batch.next_state),  # True/False序列
            device=self.device, 
            dtype=torch.bool
        )
        # non_final_mask: [True, False, True, ..., True] (64个)
        
        # 【步骤5】提取所有非终止状态
        non_final_next_states_list = [s for s in batch.next_state if s is not None]
        non_final_next_states = torch.cat(non_final_next_states_list) if non_final_next_states_list else None
        # 假设64个中有60个非终止，则shape: (60, 52)
        
        # 【步骤6】拼接当前状态和动作、奖励
        state_batch = torch.cat(batch.state)            # (64, 52) - 所有状态
        action_batch = torch.cat(batch.action)          # (64, 1) - 所有动作
        reward_batch = torch.cat(batch.reward)          # (64,) - 所有奖励
        
        # 【步骤7】计算当前Q值：Q(s,a)
        # policy_net(state_batch)返回所有状态的Q值: (64, 5)
        # gather(1, action_batch)提取每个状态对应动作的Q值: (64, 1)
        state_action_values = self.policy_net(state_batch).gather(1, action_batch)
        # state_action_values.shape: (64, 1)
        
        # 【步骤8】计算目标Q值
        # 初始化为全0
        next_state_values = torch.zeros(self.config['batch_size'], device=self.device)
        
        # Double DQN: 分离选择和评估
        with torch.no_grad():                           # 目标网络不需要梯度
            if non_final_mask.any() and non_final_next_states is not None:
                # 【Double DQN关键】用policy网络选择动作
                next_actions = self.policy_net(non_final_next_states).argmax(1, keepdim=True)
                
                # 用target网络评估这些动作的Q值
                next_state_values[non_final_mask] = self.target_net(
                    non_final_next_states
                ).gather(1, next_actions).squeeze()
        
        # 【步骤9】计算目标Q值
        # 公式：Q_target = reward + γ * Q(s',a*)
        # γ=0.99，奖励可能是负的
        expected_state_action_values = (next_state_values * self.config['gamma']) + reward_batch
        # shape: (64,)
        
        # 【步骤10】计算TD-error(用于PER)
        # TD-error = |现在Q值 - 目标Q值|
        # 反向传播前计算，用于后续更新优先级
        td_errors = (state_action_values.squeeze() - expected_state_action_values).detach()
        # squeeze()删除维度1: (64,)
        # detach()断开计算图，只要值不要梯度
        
        # 【步骤11】计算损失
        # 使用Smooth L1损失(也叫Huber损失)
        # 对小误差用L2，对大误差用L1，更稳定
        loss = (is_weights * F.smooth_l1_loss(
            state_action_values,                        # (64, 1)
            expected_state_action_values.unsqueeze(1),  # (64, 1)
            reduction='none'                            # 返回每个样本的损失，不求和
        ).squeeze()).mean()                             # 加权平均
        # 若不用PER，is_weights全是1，则是普通平均
        
        # 【步骤12】反向传播和参数更新
        self.optimizer.zero_grad()                      # 清空旧梯度
        loss.backward()                                 # 反向传播计算新梯度
        
        # 【步骤13】梯度裁剪(防止梯度爆炸)
        # 限制梯度范数不超过1.0(这在动态环境中很重要)
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        
        # 【步骤14】执行一步参数更新(Adam优化器)
        self.optimizer.step()
        
        # 【步骤15】若使用PER则更新样本的优先级
        if self.config['use_per']:
            self.memory.update_priorities(idxs, td_errors.cpu().numpy())
            # idxs: 这些样本在tree中的位置
            # td_errors: 对应的TD-error，用来计算新优先级
        
        # 【步骤16】返回平均损失值
        return loss.item()                              # .item()把张量转为Python标量
    
    def update_target_network(self):
        """
        【更新目标网络】将policy_net的参数复制到target_net
        
        工作流程:
            1. 获取policy_net的当前权重
            2. 完整复制到target_net
        
        调用频率:
            - 每隔'target_update'个episode调用一次(默认10)
            - 这样target网络更新比较慢，提供稳定的目标
        
        为什么要两个网络?
            - policy_net：每一步都更新，用于生成贪婪动作
            - target_net：更新缓慢，用于计算目标Q值
            - 分离避免Q值不稳定(自己追自己)
        """
        # load_state_dict(...)加载新权重
        # policy_net.state_dict()返回所有参数的字典
        # policy_net一直在更新，target_net偶尔同步
        # self.target_net.load_state_dict(self.policy_net.state_dict())
        """软更新目标网络: θ_target = τ*θ_local + (1 - τ)*θ_target"""
        for target_param, local_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(
                self.config['tau'] * local_param.data + (1.0 - self.config['tau']) * target_param.data
            )

    def save(self, path):
        """
        【保存模型】将训练好的权重和优化器状态保存到文件
        
        参数:
            path: str，文件路径(e.g., './models/best_model.pth')
        
        保存内容:
            - policy_net权重
            - target_net权重
            - 优化器状态(用于恢复训练)
            - 训练步数(用于恢复ε衰减进度)
        """
        # 创建字典，包含所有需要保存的信息
        checkpoint = {
            'policy_net': self.policy_net.state_dict(),     # policy网络参数
            'target_net': self.target_net.state_dict(),     # target网络参数
            'optimizer': self.optimizer.state_dict(),       # 优化器状态(如Adam的动量等)
            'steps_done': self.steps_done,                  # 已走步数(用于ε计算)
        }
        
        # 用torch.save()把字典序列化到文件
        torch.save(checkpoint, path)                    # 保存到path
    
    def load(self, path):
        """
        【加载模型】从文件恢复已训练的模型
        
        参数:
            path: str，文件路径(e.g., './models/best_model.pth')
        
        恢复内容:
            - 所有权重(policy_net和target_net)
            - 优化器状态(恢复动量等)
            - 训练步数(恢复ε进度)
        
        用途:
            - 继续训练(warm start)
            - 测试已训练模型
            - 模型迁移到新环境
        """
        # 用torch.load()从文件读取checkpoint字典
        checkpoint = torch.load(path, map_location=self.device)  # 反序列化并映射到当前设备
        
        # 恢复网络权重
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        
        # 恢复优化器状态(包含Adam的学习率调度等)
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        
        # 恢复训练步数(这样ε衰减会继续)
        self.steps_done = checkpoint['steps_done']


# ================================================================================
# 【模块5】简单DQN - 基础DQN网络(用于对比)
# ================================================================================
class SimpleDQN(nn.Module):
    """
    简单DQN网络 - 标准的三层全连接网络
    
    作用：
    - 作为Dueling DQN的对照组
    - 直接从状态映射到Q值，不分离V和A
    
    架构：
    52维输入 → 256 → ReLU → 256 → ReLU → 5维输出(Q值)
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        """
        初始化SimpleDQN
        
        参数:
            state_dim: int，状态维度(52)
            action_dim: int，动作维度(5)
            hidden_dim: int，隐藏层宽度(256)
        """
        super(SimpleDQN, self).__init__()                   # 调用父类初始化
        
        # 第一层：52维 → 256维
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        
        # 第二层：256维 → 256维
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        
        # 输出层：256维 → 5维(5个动作的Q值)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
    
    def forward(self, x):
        """
        前向传播
        
        参数:
            x: Tensor，(batch, 52)状态
        
        返回值:
            Tensor，(batch, 5)Q值
        """
        x = F.relu(self.fc1(x))                             # 第一层+ReLU激活
        x = F.relu(self.fc2(x))                             # 第二层+ReLU激活
        return self.fc3(x)                                  # 输出层(不激活)


# ================================================================================
# 【模块6】简单经验回放 - 普通均匀采样(对比PER用)
# ================================================================================
from collections import deque                              # 双端队列，用于循环缓冲

class SimpleReplayMemory:
    """
    简单经验回放 - 均匀随机采样
    
    对比：
    - SimpleReplayMemory：所有样本等权重，均匀随机采样
    - PrioritizedReplayMemory：按优先级采样，难样本优先学
    
    优点：
    - 实现简单，内存占用少
    - 当样本足够多时，均匀采样也能收敛
    
    缺点：
    - 样本利用效率低(难的样本可能很少被学到)
    - 收敛速度慢(需要更多样本)
    """
    def __init__(self, capacity):
        """
        初始化简单经验回放池
        
        参数:
            capacity: int，最多存多少个经验(50000)
        
        使用deque(maxlen=capacity)实现循环队列：
        - 自动淘汰最老的数据
        - append()操作O(1)时间复杂度
        """
        # deque(maxlen=N)：最多存N个元素，新元素加入时老元素自动弹出
        self.memory = deque(maxlen=capacity)
    
    def push(self, *args):
        """
        【添加经验】
        
        参数:
            *args: 可变参数，展开为(state, action, next_state, reward)
        """
        # 直接append到deque
        # 如果超过capacity则最老的自动删除
        self.memory.append(args)
    
    def sample(self, batch_size):
        """
        【采样一个批次】均匀随机采样
        
        参数:
            batch_size: int，采样多少个(64)
        
        返回值:
            list，长度64的Transition对象列表
        """
        # random.sample(population, k)：从population中无放回地随机抽取k个
        # 时间复杂度O(k)
        return random.sample(self.memory, batch_size)       # 返回64个样本
    
    def __len__(self):
        """
        【获取样本数】
        
        返回值:
            int，当前存储的样本数
        """
        return len(self.memory)                             # 返回deque的长度
