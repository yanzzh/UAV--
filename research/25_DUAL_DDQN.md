# 双流 GNN-DDQN 实验协议

训练 81000–81127，每个种子一个初始可达图，交替 60/80 节点，2 km 通信半径，ARQ2，双流周期 50 ms，时限 150/350 ms，发包 600 ms。筛查 130000–130011，评估发包 2000 ms。筛查后固定 cost 版本与 reserve 调度，配对复验 134000–134023，每密度 24 图。复验按两种路由 × 两种调度，分别与同调度下的 ahead、同路由下的 FIFO 比较，并直接比较组合方案与 ahead + FIFO。主比较为 cost + FIFO 相对 ahead + FIFO。沿用关键流提升 ≥3 个百分点且拓扑配对区间下界大于零、普通流下降不超过 2 个点、每原包平均服务时间不超过 105% 的标准。不得用重新挑选权重替换上述复验结果。

## 第一部分实现

沿用原并发引擎、候选掩码、图观测、单跳两次发送上限和两跳负载前瞻算法。新网络在动作节点上聚合出边消息，未沿用旧的单流权重。每个动作拥有 15 个输入，包括一跳耗时、链路丢包、忙占用、队长、推进速度、两跳分数、时限余量和优先级。九维后继特征经过共享 MLP，在有效邻接掩码内取最大值和均值，聚合后输出动作价值、到终止的剩余耗时残差、按时成功 logit。耗时预测包含失败终止，不能当成成功交付时延。

行为策略以两跳规则为主，有 22% 概率在得分至少为最优正分 45% 的动作中均匀抽样。相同包连续决策按时间连接，忙等待和重传成本计入发起该动作的转移。使用同一离线样本，两个训练目标分别以 42–45 初始化，固定训练 1500 次参数更新，批量 48，AdamW 学习率 0.0015。三步回报折扣 0.985，在线网络在候选支持集选取动作，软更新目标网络评估，插值系数 0.02。目标截断到 [−4,2]。总损失为 TD 平滑 L1 + 0.4 倍时间残差平滑 L1 + 0.1 倍按时送达二元交叉熵。使用末次权重，不按评估结果选训练种子。

基础奖励为 (Δ距离 / 130 − Δ时间)/100 − 0.002 × 服务毫秒数，加终止时成功正奖或失败负奖，关键包幅度 1.1，普通包 0.8。Δ距离为向目的地推进米数，失败终止的最后动作按零推进处理。第二轮在此基础上再扣 0.004 × 服务毫秒数和 0.003 × 非服务耗时毫秒数。当前训练按单个原包的表现归因，未直接估计本次动作对其他包的外部代价。

评估使用四组参数输出的均值，不是四次独立重复实验。最高两跳分数非正或候选唯一时沿用两跳规则。否则候选必须达到最佳分数的 45%。pure 在该集合取 Q 最大动作。blend、safe 和 cost 分别计算 Q − 0.35 × 耗时残差 + 0.12 × 成功 logit + λ × 两跳分数/150，输入分数特征截断在 [−4,4]，λ 分别取 1、2.5、2.5，前两者用基础权重，cost 用第二轮权重。adaptive 是额外探索，只有两跳原选接收端忙、存在排队或推进速度低于剩余所需速度时，才执行 cost 改选。

## 第二部分实现

fair 按剩余距离和剩余时限做队首准入。在存在排队竞争且目的地超出一跳时，关键流和普通流分别采用 135 和 175 米/毫秒的预测推进速度，其他情况用 185。距离超过速度乘剩余时间则主动拒绝，全部计入失败。reserve 额外按入队时间给关键流提前 8 ms，普通流在本节点等待至少 12 ms 则提前 20 ms。该规则没有严格的带宽份额保证。两种调度均不抢占在途发送。拒绝率和按时率分别报告。

## 运行

在原工程根目录执行以下命令。已运行的原结果保存在 runs/dual_learn_dev、runs/dual_learn_hold。重新训练会覆盖同名权重，用新输出目录区分不同版本。图采集按种子跳过已有文件。开发参考目录 runs/dual_v1 必须先按 research/24_DUAL_PLAN.md 生成。

```bash
python3 collect_dual.py
python3 train_dual.py --variant base
python3 train_dual.py --variant cost
python3 run_dual.py runs/recheck_dev --routes pure blend safe cost adaptive --sched fifo
python3 run_dual.py runs/recheck_dev --routes ahead --sched fair reserve
python3 compare_dual_learning.py runs/recheck_dev --ref runs/dual_v1
python3 run_dual.py runs/recheck_hold --routes ahead cost --sched fifo reserve --start 134000 --count 24
python3 compare_dual_learning.py runs/recheck_hold
MPLBACKEND=Agg python3 -m unittest discover -s tests
```

comparisons.csv 的对照由 ref_route 与 ref_sched 指明。时间单位毫秒，critical 和 normal 为两流按时率（%），critical_pp 和 normal_pp 为百分点差，cost_pct 为全部服务时间除以全部原包数后的相对变化百分比。change_pct 统计所有决策请求中的改选比例，包含接收端忙时的重复请求。配对 bootstrap 使用拓扑为抽样单位，20000 次，区间未经多重校正。共享初态不保证不同路由逐链路消耗同一随机抽样。训练和评估都没有使用未来事件作为推理特征。

观察到首批部分拓扑上组合方案的收益后，追加独立开发复验 135000–135023，每密度 24 图。固定 ahead + FIFO、cost + FIFO、cost + reserve 三个臂，不做重新训练、筛图或修改参数。追加批次单列，合并只作探索性汇总。

```bash
python3 run_dual.py runs/recheck_extra --routes ahead --sched fifo --start 135000 --count 24
python3 run_dual.py runs/recheck_extra --routes cost --sched fifo reserve --start 135000 --count 24
python3 compare_dual_learning.py runs/recheck_extra
```

原始结果目录使用 runs/dual_learn_dev、runs/dual_learn_hold、runs/dual_learn_extra。运行 python3 audit_dual_learning.py 可检查这三批的预期组合、记录数、每流包数和截止口径参数，生成 runs/dual_learn_pooled 中的三臂合并表，并生成 runs/ddqn_dual/hashes.json。合并的 JSON 为已运行结果的副本，不能重复计作独立实验。参照臂 ahead + reserve 只在首批存在。
