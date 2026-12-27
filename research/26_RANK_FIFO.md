# 固定 FIFO 的候选排序训练及低拒绝调度

训练种子 82000–82191，筛查 130000–130011。冻结比较选 rankmix（新图网络输出与 0.85 倍归一化两跳推进分数组合）对 ahead，主指标关键流按时率。两者全部采用 FIFO、同一 ARQ2 和相同局部图。额外比较旧版 cost + FIFO。冻结开发复验使用 136000–136031，每密度 32 图，初始源宿连通。关键流提高至少 3 个百分点、配对 95% 区间下界大于 0、普通流下降不超过 2 个百分点、每原包服务开销增加不超过 5% 才算达到约定标准。调度单独在 rankmix 上比较 reserve、soft 和 FIFO。保留全部拓扑，不以组合方案替代 FIFO 判定。

## 方法细节

在原先记录所选动作回报的基础上，增加全部有效动作的相对服务代价标签。只在训练采样阶段，从目的节点对初始于当前时刻的链路图执行反向最短路，移除当前发送节点，避免路径立即折返。每个发送节点的后续代价最多缓存一个 25 ms 时间格，不读取未来拓扑。静态估计单跳耗时 t 按距离计算，代价为 t(1+p) + 0.35 max(0,t−10) + 0.8；首跳改用实际可观测时延、忙状态及队长。候选代价减去当前最优代价，截断到 40 ms。该标签是静态近似，不能保证动态环境中成功。部署推理不导入全图教师。

网络沿用动作图的最大值与均值消息聚合。损失为三步 DDQN 的平滑 L1，加 0.25 倍动作排序交叉熵、0.4 倍相对代价预测平滑 L1 和 0.08 倍成功分类损失。动作排序的目标分布为 softmax(−相对代价/4)，网络预测取 softmax(Q/0.20)，两者均掩蔽无效动作。奖励沿用 cost 的推进、时间、服务和终止代价，所有可行动作均参与下一步 DDQN 选择。独立初始化 42–45，各 2000 次参数更新，末次权重等权集成。train_rank.py 训练窗口 600 ms，复验发包窗口 2000 ms，两条流均每 50 ms 一包，时限 150/350 ms，相位 0/10 ms。时间单位 ms。

rank 以 Q−0.35×相对代价预测+0.06×成功 logit 排序；rankmix 再加 0.85 倍归一化两跳速度。两者都含两跳分数特征。lean 在 rankmix 上扣除 0.035 倍单跳预期服务耗时与正向推进距离/150 的差，差值截断在 [−4,16]。lean 只作追加开发消融，避免用事后调参代替冻结比较。

soft 在每个节点按队列进入时间排序，估计剩余裕量为剩余时限减去剩余直线距离/150。裕量在 [−5,60) 的关键包提前 9 ms，裕量低于 −5 的包后移 15 ms，不主动丢包、不抢占在途服务、不修改原截止时间。quota 额外限制每个流累计拒绝数不超过已到达包数的十分之一，且必须满足队首存在竞争、目的地在一跳外、剩余所需推进速度大于等于 200 m/ms 等条件。全流计数需要共享状态，仿真未计控制消息。原 reserve、soft、quota 的失败与原包服务都使用同一分母。soft 与 FIFO 的拒绝数为零，但仍可能发生超时、链路失败或跳数用尽。

追加探索为在相同 32 图上，对 rankmix 固定路由补跑 quota，比较零拒绝与低拒绝情况下的代价。该组在检查部分 soft 对照后增加，单列结果。

事后复核选择上一轮首个复验批次 134000–134023 的全部图，用完全相同的 rankmix 权重与 FIFO 重跑，参照沿用 runs/dual_learn_hold 内的 ahead 与 cost。该批用于检验拓扑批次敏感性，之前已查看过基线结果，不能替代 136000 批次，更不能作为正式测试。

## 复现方法

在原工程根目录执行。下列命令列出新增实验。原有 runs/dual_v1、runs/dual_learn_dev 及 runs/dual_learn_hold 提供历史参照。collect_rank.py 与 run_dual.py 会跳过已生成的同名样本；train_rank.py 运行会替换 rank42–45 权重，修改训练配置后请先备份原批次、另选输出目录，避免混用旧评估结果。原有 cost 和 TP 权重不受影响。

```bash
python3 collect_rank.py
python3 train_rank.py
python3 run_dual.py runs/rank_dev --routes cost --sched soft quota
python3 run_dual.py runs/rank_dev --routes rank rankmix lean --sched fifo
python3 run_dual.py runs/rank_hold --routes ahead cost rankmix --sched fifo --start 136000 --count 32
python3 run_dual.py runs/rank_hold --routes rankmix --sched soft reserve quota --start 136000 --count 32
python3 run_dual.py runs/rank_replay --routes rankmix --sched fifo --start 134000 --count 24
python3 audit_rank.py
MPLBACKEND=Agg python3 -m unittest discover -s tests
```

- runs/ddqn_rank/train 包含 192 个训练拓扑的转移及配对标签文件；同目录上一级含参数、损失记录和校验清单。训练种子 82000–82191 对应交替 60、80 节点，初始源宿可达，无人为补连。训练窗口内每个拓扑生成 24 个原包。图网络未使用测试场景全图、未来队列或最终包状态作为输入。
- 输出目录中 rates.csv 是各策略两个流的按时率、平均等待、服务、超时、链路失败、主动拒绝等。分母均为原包；per_success 是所有原包累计服务时间除以全部按时原包数。effects.csv 以策略减参照，critical_pp 和 normal_pp 为百分点差，cost_pct 是每原包累计服务毫秒数的相对变化。服务时间包含重传和各类失败，未包括本地模型推理、邻居信息传播和共享计数开销。
- by_topology.csv 对应逐图差值，sensitivity.csv 含逐图差值中位数、逐一去掉任一拓扑时的均值范围、关键流胜平负。统计按物理拓扑配对，使用 20000 次 bootstrap 百分位区间，未做多重比较校正。每个密度每张图只用一个初始信道随机状态，不同决策后后续抽样未逐边对齐。共享源宿的两条逻辑流均每 50 ms 发一个 12000 bit 的包，时限 150/350 ms；初始相位分别为 0/10 ms，评估窗口 2000 ms，每流 40 包。结论不直接外推到其他负载和无线环境。

## 追加压力触发对照

在查看前述结果后增加 pressure 调度，保留先前结果。仅当本节点同时至少两个包等待、且最早已等 12 ms 时，激活 quota 的排序与准入，其余时刻执行 FIFO。仍适用每流累计 10% 限额。与相同路由相同种子的原表配对。这是事后对照，不能当作新独立复验。执行 audit_rank.py 前需补齐本批：
```bash
python3 run_dual.py runs/rank_pressure --routes rankmix --sched pressure --start 136000 --count 32
python3 audit_rank.py
```
