# 共同 BRGEMM 合并后的 Prefill G→N→A

2026-12-21。独立分支 `research/amx-kda-prefill-common-merge-20261221`，测量源码提交 `fdca1f5b49f21bda925fc316dd192e5865380da0`。按用户要求将incoming BRGEMM合并纳入N的基础工程实现，重测新节点的直接收益。所有预检、功能验证和采样在AMX Docker内执行。

## 更新后的直接效果

固定 **P64物理核 / B1 / L4096 / H32 / D128**，真实首个KDA层输入：

| 直接对照 | baseline→candidate latency/ms | 配对加速比 | 延迟降低 | 三组速度比范围 |
|---|---:|---:|---:|---:|
| G→N | 11.198→8.503 | **1.317×** | **24.06%** | 1.292–1.328× |
| N→A | 8.517→4.938 | **1.725×** | **42.02%** | 1.720–1.756× |
| G→A | 10.877→4.982 | **2.183×** | **54.20%** | 2.164–2.230× |

**G→N为1.317×，N→A为1.725×，直接G→A为2.183×。** 每一步的三个实际pair均为正。N→A现在不包含关闭→开启incoming合并的差异，仍支持完整单核架构优化包的明确净收益。

每条边3组A/C/A、每臂一次。速度比为三个直接pair比值的中位数，latency取该中位比值所属的同一pair，见 `representative_pairs.csv`。baseline为前后两次baseline调用的平均值；各表行来自独立对照，不能拼成同一延迟链。另保留各latency自身中位数的 `summary.*`，其两列不一定来自同一pair。总收益直接测量，不将两步速度比相乘。

## 实施后的边界

| 节点 | 配置 | 数据流及实现 | 每chunk BRGEMM |
|---|---|---|---:|
| G | C64；canonical GPU-flow V7 | CPU/AMX上的GPU式staged流程，保留inverse、U/Z recompute、state snapshots及独立output | 原staged划分 |
| N | **C64/W1/flags4** | 一worker独占完整head，时间轴串行；普通SIMD系数/solve、operand处理，持久workspace，incoming合并 | **3** |
| A | **C32/W8/flags3** | 同一head executor、同样合并，再加入寄存器组织、operand生成/转换/布局协同和C/W调整 | **3** |

N使用已有连续p.rb/inter布局，将两次m-row incoming调用组织成一次2m-row调用。没有新增拼接buffer或state packing；N/A均每chunk生成一份state B operand。C32增加总chunk数，所以共同“每chunk三次”不意味着全序列调用总数相同。

辅助节点同步为R=C64/W1/flags5、RP=C64/W1/flags3、A_no_P=C32/W8/flags5、A_no_R=C32/W8/flags2。新N→R保持合并，只加入寄存器模块；R→RP保持合并，只加入operand模块；RP→A调整C/W。本轮没有重跑内部消融。

通用矩阵合并属于N/A工程底座，不单列为A的架构贡献。G→N仍是算法/表示/dataflow与合格工程实现的完整包，不能单独归因于inverse或某项state I/O。

## 代码与产物

`bench/diagnose_prefill.py` 新增显式 `common_incoming_merge=true` 的节点策略；省略或false保持旧配置的测量语义。主flow变体、功能验证和worker audit都使用新N=flags4，新增真实输入下新旧N逐位检查。节点定义同步到README和实施方案，旧评审中的四次BRGEMM描述明确标为旧边界。

原生flags4已在上一轮独立开关实现中编译并验证，本轮复用 `build/native/prefill_pack_gemm_split/kda_head_reuse_20261202.so`，不重新编译、不覆盖canonical private .so、不增加第二份runner或kernel源码。

- 复用native .so SHA256：`cf8bf4e093964db4f90e1aae4e2d64a7f8494a3b746bda1ec0db1c774bc4588f`；准确flags/source见[构建记录](../prefill_pack_gemm_split_20261221/build_receipt.json)。
- 保留canonical private .so：`a9862002f71bd29b550e161dd0583142bf899fe2c28ea84a031738f119216326`。
- G .so：`810e70e69515742dbeb725ab705e6b1c2f104431d8d43f33a877697ac8995348`。

源码和G/native二进制哈希在Docker内核对通过。A/G计算实现未改变；本轮修改的是N的节点策略及核验。

## 输入和时钟

复用AMX的 `research/kda_system/inputs/fixtures/prefill_module_l4096.pt`，SHA256：
`e9a54063e86eae08e5ac2650ca08d59c5776f5ffb16c5414ab314fcf1111e8ec`。
一个回放进程，零新模型加载。

与上一轮G/N/A对照同协议：持久QKV、activated gate、beta、prefix buffer逐臂覆盖相同数据，相同state reset，均在kernel时钟外，无逐臂大块tensor/storage创建。G消费上游chunk64 FP32顺序累加prefix；该上游时间排除，G→N不计省去prefix计算的收益。未使用decode cold_all。

主时钟是完整run_out C++ body，计入验证、共同output清零、完整recurrence、正常OpenMP派发和结束同步；排除Python/torch.ops/C10、conv/gate/norm、input refresh和state reset。主时钟无逐chunk phase clock，也不由phase相加构造。

P64逐核绑定到48–79、88–119，两个物理组各32核，预留全部SMT兄弟。N/A实际32head owner，每组16，64-worker正常入口和结束同步均计入。G保留原staged划分；binding_after_G_via_N_audit仅核验公共team绑定，不代表G活跃任务数。

## 验收与波动

- G新入口与canonical入口output/state逐位一致；A与production private pv1逐位一致。
- **新N flags4与旧N flags0的output和完整state逐位一致，NRMS=0**。
- N/G output/state NRMS为0.002883/0.000790，A/G为0.002994/0.000792，均finite且满足采样前既定0.02界限。
- 27次主调用全部核对本版本output/state；native/G workspace和G initialized bytes主区间增长均为0。
- 三条边A/A最大差异分别为3.99%、1.05%、3.78%，全部样本保留，无删点、自动门禁或扩测。
- wrapper退出0，恢复complete=true、errors=[]、affinity_mismatches=[]，helper已移除。原始记录保留不可迁移kernel线程和IRQ限制，不宣称OS完全无扰动。
- Docker内复算27样本对应9个pair，核对新N/A flags、CPU单核mask、chunk覆盖、0/16/16 owner均衡及哈希/恢复，见 `verification.json`。

## 与旧边界的关系

| 直接对照 | 旧边界实测 | 新边界本轮实测 |
|---|---:|---:|
| G→N | 1.314× | **1.317×** |
| N→A | 1.706× | **1.725×** |
| G→A | 2.187× | **2.183×** |

旧值来自[此前直接对照](../prefill_flow_ablation_20261221/REPORT_CN.md)，当时N=flags0、A=flags3。两轮收益量级一致；不同回放之间的小幅变化不能作为BRGEMM合并的独立因果收益。本轮只核验旧N→新N的数学一致性，没有为此另测性能边。

[拆分实验](../prefill_pack_gemm_split_20261221/REPORT_CN.md)已表明单独合并无稳定正收益，合并后再加operand优化仍有明确收益。因此，移入共同底座使设计归因更清晰；本轮直接确认新N→A仍约1.7×。旧内部百分比不重标，也不与本轮拼接总收益。

这是P64/B1/L4096单负载设计证据，不替代多长度或layer/model论文矩阵。任务由三条直接边回答后停止，未增加内部消融、其它负载或campaign。

## 保存与复现

主数据在 `samples.jsonl`、`pairs.json`、`summary.*`、`representative_pairs.csv`；功能、worker audit、provenance、verification及恢复完整保留。`raw_context.tar.gz` 压缩保存隔离snapshot/ready/events/audits/restored和helper日志，校验见manifest。大capture和.so按现行规则留在AMX，代码由Git恢复。

AMX宿主机命令（输出路径必须不存在）：

```bash
bash research/kda_system/bench/run_isolated.sh \
  research/kda_system/results/prefill_common_merge_20261221/config.json \
  research/kda_system/build/runs/prefill_common_merge_reproduce \
  64 600 prefill_ablation interleaved
```
