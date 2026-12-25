# research_v3首批运行记录

## 复现命令

解释器：E:/software/anaconda/anaconda_envs/learn_pytorch/python.exe。

```powershell
.\scripts\run_stage1.ps1 -Mode test
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' run_research_stage1.py matrix --scenarios 10
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' run_research_stage1.py train --episodes 100 --scenarios 5 --connected-training
& 'E:\software\anaconda\anaconda_envs\learn_pytorch\python.exe' run_research_stage1.py matrix --scenarios 10 --checkpoint runs/research_v3/20261212_144909_032113_train/checkpoints/best_model.pth
```

## 测试与训练

33项测试通过。100轮中Deadline为100/200/350/600ms的轮数分别为27/25/22/26，
参数实际更新，开发验证宏平均按时率由0变为15%、30%（每种时限仅5局）。
训练使用连通条件采样，无保底连通；训练59次链路失败、40次超时、1次成功。
该样本说明正终止反馈稀少，不代表训练已充分或稳定收敛。
训练预热回放64、每4环境步优化是开发配置，与历史1024/12不同，不能混比。

## 相同场景的模型与基线

结果目录：runs/research_v3/20261212_145001_932181_matrix/。
每组10个初始场景，使用验证种子100000起；不是独立测试集。

| 连通条件诊断按时率 | 100ms | 200ms | 350ms | 600ms |
|---|---:|---:|---:|---:|
| 地理贪心 | 0% | 10% | 30% | 30% |
| 单跳最小时延 | 0% | 0% | 10% | 10% |
| 随机 | 0% | 0% | 0% | 0% |
| TS-GNN/DDQN（100轮） | 0% | 10% | 20% | 20% |

未经筛选随机场景下，这一小样本所有方法按时率均为0，完整失败记录保留。
当前模型没有优于地理贪心；不能声称论文目标已经实现。
不从这10局推断可靠性目标、显著性或泛化。不同Deadline中未来随机事件也可能
因路线/终止时刻不同而变化，仅保证共享初始场景与初始RNG状态。

## 持续包流诊断

绝对周期50ms、10包、预热1000ms，分别保留严格随机与连通初始化。
严格随机样例初始不可达，三种基线均无转发；连通样例存在转发但均未按时送达。
这是串行包处理模型的诊断，不能解释为并发自组织网络的真实吞吐量。
后续必须区分源端排队、网络内并发转发与复制竞争，才能开展M4联合优化。

## 下一步

优先落实M2：可达性/静态时限难度标签、强时限启发式，以及明确的服务/并发事件模型。
随后检查时限输入的表达与候选截断，按单因素、多种子进行M3开发。
相关工作全文核对仍需完成；候选创新点均为假设。
