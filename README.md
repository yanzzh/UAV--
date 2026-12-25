# 时间敏感性飞行器自组网路由框架

一个基于深度强化学习的通用UAV时间敏感性路由技术框架

## 当前研究入口

会议论文的研究目标、阶段计划、方法和执行记录见 [research/README.md](research/README.md)。
当前只推进第一部分时限路由、第二部分固定路由下的可靠性增强；联合优化留在第三部分。
初始可达重采样后的400图诊断及40/60/80节点密度安排见
[research/17_CONNECTED_TOPOLOGY_RESULTS.md](research/17_CONNECTED_TOPOLOGY_RESULTS.md)。
第一部分已完成1800轮参数/引导探索开发训练，单包有改善但负载新场景优势未稳定复现；
最新参数与结果见 [research/18_ROUTING_OPTIMIZATION.md](research/18_ROUTING_OPTIMIZATION.md)、
[research/20_ROUTING_LOAD_RESULTS.md](research/20_ROUTING_LOAD_RESULTS.md)。
最新共享资源重传/复制对照使用 `configs/research_v4.json`。
下列早期第一部分入口仍使用research_v3，历史time_queue_v2结果单独保存，不能混写实验版本。
使用已配置的learn_pytorch解释器：

```powershell
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' run_research_stage1.py matrix --scenarios 10
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' run_research_stage1.py train --episodes 100 --scenarios 5 --connected-training
```

这些是开发诊断，不是正式性能结论。矩阵可通过 `--checkpoint <路径>` 加入训练模型。
研究profile启用严格截止、真实独立链路丢包、统一终止奖励和观测/执行成本对齐。
持续包流入口目前采用串行包处理，尚不支持并发MAC或复制资源竞争。

新增共享资源事件后端 `stage1_routing/concurrent_simulator.py`，通过
`run_research_concurrent.py --scenarios 3 --packets 6` 运行开发试验。
该后端实现节点半双工竞争及公共节点故障，尚非完整无线MAC/干扰模型。
M2和三种子开发结果见 `research/09_M2_RESULTS.md`、`research/10_M3_ABLATION.md`。

第二部分当前开发入口使用同一事件时间线计算所有副本的资源竞争、原始包首达和消除：

```powershell
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' run_arq_controls.py --scenarios 10 --seed-base 113000
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' run_frer_controls.py --scenarios 8 --seed-base 114000
```

方法固定、没有联合训练。旧版动态FRER逐副本聚合的结果不能替代共享资源实验；
审计范围、对照和统计限制见 [research/16_FRER_AUDIT.md](research/16_FRER_AUDIT.md)。

## 已验证的本机第一阶段环境

使用已有 Conda 环境 `learn_pytorch`，解释器为
`E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe`。
已验证 Python 3.10.19、PyTorch 2.9.1 CPU 版；依赖版本见
`requirements-stage1-tested.txt`。项目 VS Code 设置已指定该解释器。
普通终端中的 `python` 仍可能指向 Anaconda base（Python 3.13），请使用以下入口：

```powershell
.\scripts\run_stage1.ps1 -Mode check
.\scripts\run_stage1.ps1 -Mode smoke
.\scripts\run_stage1.ps1 -Mode test
.\scripts\run_stage1.ps1 -Mode train
```

`smoke` 使用临时目录执行 5 轮小规模训练，验证参数更新、模型保存加载和
3 轮评估；结束时自动清理其临时输出。它只验证程序能运行，不代表收敛或性能。
`train` 使用正式训练配置，当前默认 3000 轮，输出到 `stage1_routing/experiments/`。
启动脚本支持通过 `-PythonPath` 指定其他解释器。

`test` 自动发现 `tests/` 下的测试，覆盖路由终止、等待时延、动作映射、
逐包时间与端点、GNN 有向聚合及 padding、DDQN 目标值等边界条件。
核查结果与行为变化见 `STAGE1_REVIEW.md`。
后续实验以 `STAGE1_EXPERIMENT_DESIGN.md` 为当前设计依据，早期方案可修订。
已执行的失败诊断、仿真时间修复及奖励对照见 `STAGE1_FAILURE_ANALYSIS.md`。
当前仿真版本为 time_queue_v2：传播时延使用米/300000得到毫秒，
队列到达与服务以10ms为参考单位按实际耗时推进。旧实验不能直接混合比较。

`evaluate_stage1_protocol.py <实验目录> --episodes 30` 可在配对初始场景下
比较模型、随机、地理贪心和链路质量贪心；默认使用开发验证集，分别报告
未经筛选随机拓扑和连通诊断。`--split test` 留待方案冻结后使用。

中等规模试训使用 `trial_stage1.py`，默认 40 节点、300 轮训练、每 50 轮
在同一验证种子上评估 50 局。验证使用独立环境并恢复训练随机数状态。
输出配置、检查点、TensorBoard 日志、`report.json` 与 `curves.png` 至
`runs/stage1_trial/`。验证集参与选模，不视为最终独立测试集。

```powershell
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' trial_stage1.py
```

## 当前代码结构

```text
common/          公共 Flow、Packet 数据结构
stage1_routing/  第一部分：动态网络逐包路由
stage2_frer/     第二部分：FRER复制、消除与调度
configs/         实验配置
scripts/         辅助运行脚本
experiments/     实验结果
```

第一部分训练的兼容入口为：

```bash
python train_gnn_router.py
```

根目录入口实际调用 `stage1_routing.train_router`。

## 📋 功能特性

### 1. **增强型路由环境** ([stage1_routing/enhanced_routing_env.py](stage1_routing/enhanced_routing_env.py))
- ✅ **动态拓扑**: 节点实时移动，链路动态变化
- ✅ **链路质量评估**: RSSI、SNR、丢包率、延迟、带宽多维度评估
- ✅ **时间约束**: Deadline机制，支持不同业务QoS需求
- ✅ **多业务优先级**: EMERGENCY/REAL_TIME/NORMAL/BACKGROUND
- ✅ **智能奖励函数**: 距离引导 + 链路质量 + 时间敏感性

### 2. **先进强化学习算法** ([stage1_routing/ts_gnn_router.py](stage1_routing/ts_gnn_router.py))
- ✅ **Double DQN**: 缓解Q值过估计
- ✅ **注意力图消息传递**: 聚合节点和链路特征
- ✅ **普通 Q 打分头与均匀经验回放**: 当前训练基线
- Dueling、优先经验回放（PER）尚未实现，不应写入当前方法的已实现部分。
- ✅ **动作掩码**: 只选择有效邻居，加速收敛

### 3. **完整训练框架** ([stage1_routing/train_router.py](stage1_routing/train_router.py))
- ✅ **模块化配置**: JSON配置文件管理
- ✅ **自动评估**: 定期测试成功率、按时率
- ✅ **TensorBoard可视化**: 实时监控训练过程
- ✅ **检查点保存**: 自动保存最佳模型

## 🚀 快速开始

### 安装依赖
```bash
pip install torch numpy networkx matplotlib tensorboard
```

### 运行训练
```bash
python train_gnn_router.py
```

### 可视化训练过程
```bash
tensorboard --logdir=./experiments
```

## 📊 关键性能指标

| 指标 | 说明 |
|------|------|
| **成功率** | 到达目的节点的比例 |
| **按时率** | 在Deadline内到达的比例 |
| **平均延迟** | 端到端平均延迟(ms) |
| **平均跳数** | 路由路径长度 |

## 🔧 配置说明

### 环境配置 (TrainingConfig.env_config)
```python
{
    'num_nodes': 10,           # 网络节点数
    'area_size': 1000.0,       # 区域大小(m)
    'comm_range': 350.0,       # 通信范围(m)
    'max_neighbors': 5,        # 最大邻居观测数
    'max_steps': 20,           # 单局最大步数
    'node_speed_range': (5, 15),  # 节点速度范围(m/s)
    'service_class': ServiceClass.REAL_TIME,
    'deadline': 500.0,         # 时间限制(ms)
}
```

### 智能体配置 (TrainingConfig.agent_config)
```python
{
    'gamma': 0.99,             # 折扣因子
    'lr': 3e-4,                # 学习率
    'batch_size': 64,          # 批次大小
    'memory_size': 50000,      # 经验池容量
    'tau': 0.005,              # 每轮结束后软更新目标网络
    'eps_decay': 2000,         # ε-greedy衰减速度
}
```

## 📈 升级路线图

### ✅ 已完成
- [x] 动态拓扑环境
- [x] 链路质量模型
- [x] Double DQN + 均匀经验回放
- [x] 注意力机制（图邻居聚合）
- [x] 多业务QoS支持

### 🔄 进行中
- [ ] PER、Dueling 可选增强与消融
- [ ] 多智能体协同路由
- [ ] 链路预测模块

### 📋 计划中
- [ ] PPO/SAC算法对比
- [ ] 现实场景测试(NS3/OMNeT++)
- [ ] 边缘计算任务卸载
- [ ] 能量感知路由

## 📂 项目结构

```
UAV学习/
├── common/                    # Flow、Packet等公共模型
├── stage1_routing/            # 第一部分动态路由
├── stage2_frer/               # 第二部分FRER与调度
├── train_gnn_router.py        # 第一部分训练兼容入口
├── evaluate_gnn_router.py     # 模型评估入口
├── visualize.py               # 可视化工具
├── experiments/               # 实验结果目录
│   └── ts_routing_YYYYMMDD_HHMMSS/
│       ├── checkpoints/       # 模型检查点
│       ├── logs/              # TensorBoard日志
│       ├── config.json        # 配置文件
│       └── training_curves.png # 训练曲线
└── README.md
```

## 🎯 使用示例

### 1. 自定义业务类型训练
```python
from stage1_routing.enhanced_routing_env import ServiceClass

# 紧急业务
config.env_config['service_class'] = ServiceClass.EMERGENCY
config.env_config['deadline'] = 300.0  # 更严格的时限

# 后台业务
config.env_config['service_class'] = ServiceClass.BACKGROUND
config.env_config['deadline'] = 2000.0  # 宽松的时限
```

### 2. 调整网络规模
```python
# 大规模网络
config.env_config['num_nodes'] = 20
config.env_config['area_size'] = 2000.0
config.env_config['max_neighbors'] = 8
```

### 3. 加载训练好的模型
```python
from stage1_routing.ts_gnn_router import TSGNNRouterAgent

agent = TSGNNRouterAgent(config.agent_config)
agent.load("./experiments/xxx/checkpoints/best_model.pth")
```

## 📚 参考文献

1. **Double DQN**: van Hasselt et al. "Deep Reinforcement Learning with Double Q-learning" (AAAI 2016)
2. **Dueling DQN**: Wang et al. "Dueling Network Architectures for Deep Reinforcement Learning" (ICML 2016)
3. **PER**: Schaul et al. "Prioritized Experience Replay" (ICLR 2016)

## 🤝 贡献指南

欢迎提交Issue和Pull Request！

## 📄 许可证

MIT License

---
**作者**: AI Assistant  
**更新时间**: 2026-01-08
