# 双流开发与冻结复验协议

筛查 130000–130011，60、80 节点各 12 张初始连通图。保留原 2 km 半径、50 ms 周期、两条流各 40 包，时限 150/350 ms，0/10 ms 相位，ARQ2。各运行均审计。FIFO 比路由，固定路由后比 FIFO、EDF、优先级提前 15 ms 的 aging 与普通流源端持有 15 ms 的 paced。持有时间从原截止预算扣除。

冻结复验使用新开发种子 133000–133023，每密度 24 张图。主比较为 FIFO 下 ahead 对 speed_max 和 load_aware_deadline，另加同样可见两跳的 twohop_budget。固定 ahead 的权重 0.35/0.65，队列每包估算 8 ms。每图先算关键和普通流按时率，按密度分开计算配对差和拓扑 bootstrap 95% 区间。总体稳定领先要求两个密度下相对各主要基线均提高至少 3 个百分点且区间下界大于 0，普通流下降不超 2 个百分点，平均原包服务开销增加不超过 5%。单独报告不满足项。扩展探索不替代主比较。正式测试集不参与。

## 复现

在 UAV学习 根目录运行。每个输出目录内同名场景会跳过，修改算法后请换目录。原批次分别为 runs/dual_v1、runs/dual_hold。拓扑层随机状态对齐，相同编号在不同密度下代表不同物理图。移动、排队、重传改变后，随机序列不保证逐边逐时刻对齐。

```bash
python3 run_dual.py runs/reproduce_dev --routes speed_max load_aware_deadline --sched fifo edf aging
python3 run_dual.py runs/reproduce_dev --routes aware ahead tp42 tp43 tp44 tp45 mix42 mix43 mix44 mix45 --sched fifo
python3 run_dual.py runs/reproduce_dev --routes ahead --sched aging edf paced guard
python3 analyze_dual.py runs/reproduce_dev
python3 run_dual.py runs/reproduce_hold --start 133000 --count 24 --routes speed_max load_aware_deadline twohop_budget ahead --sched fifo
python3 run_dual.py runs/reproduce_hold --start 133000 --count 24 --routes ahead --sched guard edf
python3 analyze_dual.py runs/reproduce_hold
MPLBACKEND=Agg python3 -m unittest discover -s tests
```

- TP 为 20261225_115132 批次 rb_surv_tp 训练种子 42–45 的独立冻结评估均值。MIX 为相同模型分别参与接近分数决策后的均值。没有在线集成或再训练。
- aware 使用单位时间推进量。分母为当前服务时间乘 (1 + 单次丢包率)，加接收端剩余忙时间和队长乘 8 ms。该近似未计退避、无线干扰或未来负载。ahead 在同样候选集中取 35% 一跳速度和 65% 最优两跳平均速度。第二跳从局部图读取，扣除本跳期间已消耗的接收端忙时间，排除立即回到当前节点的边。目的节点直接用本跳速度。无后继时第二项取零。得分均非正时退回最大地理推进。mix 仅在至少两个动作达到最优分数的 85% 时调用冻结网络，若网络首选位于该集合则采用。
- FIFO 维持原队列。EDF 按绝对截止时间升序。aging 以每个节点的入队时间为基础给关键包提前 15 ms。paced 在源端将普通包持有 15 ms 后入队，保留原始创建时间和时限。三者均不抢占已开始服务。guard 是后续探索的准入策略，每次检查队首，若剩余直线距离（米）超过 160 × 剩余时限（毫秒）则主动丢弃。160 m/ms 是数据包沿多跳链路的估计推进速度，与无人机飞行速度无关。可能误弃有机会送达的包，所有拒绝都算失败。guard 与 EDF 在冻结图上的对照仅评估固定 ahead 路由的调度影响。
- 所有试验进行原包时限、发送计数、半双工互斥审计。means.csv 的 critical、normal、timeout、loss、reject 列为百分数。service 是累计服务时间/全部原包，ms_per_ontime 是累计服务时间/全部按时包，均包含未成功包的成本。paired.csv 以 route/sched 减 ref_route/ref_sched，按拓扑重采样 10000 次取百分位区间，wins 和 ties 按关键流比较。未校正多重比较。
