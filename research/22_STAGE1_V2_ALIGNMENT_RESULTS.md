# 第一部分 v2（research_v5）：时限可行性门控、本地忙状态感知与并发训练对齐验证

## 改动摘要（均通过显式配置开关启用，保留 research_v4 向后兼容）

1. **共享动作层单跳时限可行性门控（`enforce_hop_deadline_feasibility`）**：
   - 过滤已知 `单跳服务耗时 + 本地接收端剩余忙时长 > 剩余预算` 的必超时动作；
   - 若存在可行动作，后续回访冷却与回退均限定在可行子集内，绝不回退到必超时动作；若全不可行则保留物理邻居避免人工队首阻塞。
   - **公平性**：所有基线与学习模型共享同一候选集合与掩码。
2. **目的节点免截断（`always_include_destination_neighbor`）**：
   - 当目的节点处于一跳物理邻域内但在 `max_neighbors=8` 截断之外时，将其保留进候选末位；所有方法同权受益。
3. **本地一跳忙/负载观测（`enable_local_load_features`，`exclude_self_from_queue_obs`）**：
   - 图节点特征从 11 维扩展至 13 维（新增 `is_busy`、`busy_remaining_ratio`），边特征从 7 维扩展至 9 维（新增 `hop_budget_fraction`、`rx_busy_budget_fraction`），完全基于本地/一跳状态，无全图或未来信息。
   - `ConcurrentPacketSimulator` 维护节点半双工剩余忙时长 `node_busy_remaining_ms`，并在队列观测中排除当前正在决策的包自身。
   - 新增同权强基线 `load_aware_deadline`，同时让 13/9 维模式下的探索教师 `local_deadline_action` 同步具备本地忙/队列感知。
4. **并发包流训练口径对齐（`stage1_routing/concurrent_trainer.py`）**：
   - 在 `ConcurrentPacketSimulator` 中加入可选的延迟 `next_obs` 拼接回调，使每跳状态转移直接覆盖真实半双工等待、下游 FIFO 排队耗时、选忙邻居等待（`busy_defer`）以及下游队列超时归因（`-100`）。

新增配置文件：`configs/conference_connected_v2.json`（`simulation_revision: research_v5`）。
新增 7 项确定性单元测试（`tests/test_stage1_v2_alignment.py`），**全量 97 项单元测试通过**。

## 受控开发验证结果（相同 10 场景 `120100–120109`，40 用例 / 240 包 / 方法）

- 训练配置：仅 120 轮并发包流训练（每轮 6 包，Deadline∈{150,200,350}ms，周期∈{50,100,200}ms），独立选模集 `121000–121009`（10 场景，每 40 轮选模），评估集 `120100–120109`（10 场景，周期 50/200ms × Deadline 200/350ms），全部通过 `audit_case` 独立审计；未触碰 200000+ 正式测试集。
- 运行目录：`runs/stage1_v2_verification/20261212_174307_620492_389e03f796/`。

| 方法（research_v5） | 按时送达率 | 成功包平均时延ms | 平均等待ms | 发送次数/包 | 超时数 | 跳数上限 | 链路丢包 |
|---|---:|---:|---:|---:|---:|---:|---:|
| geographic | 18.75% (45/240) | 164.01 | 23.38 | 6.57 | 32 | 5 | 158 |
| speed_max | 25.83% (62/240) | 105.58 | 7.85 | 9.35 | 19 | 4 | 155 |
| deadline_speed | 34.58% (83/240) | 125.03 | 8.56 | 9.08 | 15 | 3 | 139 |
| local_teacher / load_aware_deadline | 34.58% (83/240) | 130.49 | 6.04 | 9.00 | 15 | 2 | 140 |
| **concurrent_gnn_seed_42** (best_ep=40) | **29.17%** (70/240) | 146.63 | **5.09** | **6.85** | **12** | **0** | 158 |
| **concurrent_gnn_seed_43** (best_ep=40) | **31.25%** (75/240) | 138.10 | 8.89 | **7.05** | **15** | **0** | 150 |
| **两模型等权均值** | **30.21%** | 142.37 | **6.99** | **6.95** | **13.5** | **0** | 154 |

### 与此前 research_v4（同一批 10 场景 `120100–120109`）的纵向对比

- **两模型按时送达率**：从 `21.46%`（27.08% / 15.83%）提升至 **`30.21%`**（29.17% / 31.25%，**+8.75 个百分点**），两颗种子高度一致，均已超过 `geographic`（+11.46 pp）与 `speed_max`（+4.38 pp）。
- **平均等待时间**：从 `30.52ms`（27.24 / 33.79ms）断崖下降至 **`6.99ms`**（5.09 / 8.89ms，降幅 **77%**）；种子 42 的 5.09ms 低于全部基线（含 `load_aware_deadline` 的 6.04ms）。
- **超时次数**：从 `56.5` 次（52 / 61）下降至 **`13.5`** 次（12 / 15，降幅 **76%**），少于全部对比基线，`max_hops` 全部归零。
- **发送开销**：`6.95` 次/包，比 `local_teacher`（9.00）和 `speed_max`（9.35）低约 **23%**。

## 新暴露出的下一阶段瓶颈（清晰可解）

1. **链路丢包成为与最强局部启发式（34.58%）的唯一剩余差距**：
   - 模型 `link_loss` 为 158 / 150 次，高于 `local_teacher` 的 140 次；超时反而更少（12 / 15 vs 15）。
   - 根因：当前并发过程奖励沿用了 `10*progress - 1 - 5*elapsed/D`，**未计入单跳链路丢包风险（`-log(1 - p_loss)`）且每跳固定扣 `-1.0`**，导致模型偏向选择“跳数少、跨度大、边缘丢包高”的长跳，而非“稍短、低丢包”的稳健跳。
2. **中后期策略退化（ep40 最好，ep80/120 回落）**：
   - 随着 `epsilon` 衰减，网络在无风险项的过程奖励引导下逐渐滑向“贪婪长跳”，说明需要在阶段 1.3 做奖励函数（加入单跳风险项/去除过强少跳偏置）与训练稳定性（如更平滑的探索衰减或风险感知目标）单因素消融。

## 复现命令

```powershell
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' -m unittest discover -s tests -p 'test_*.py'
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' run_stage1_v2_verification.py --episodes 120 --seeds 42 43 --selection-scenarios 10 --eval-scenarios 10 --eval-interval 40
```
