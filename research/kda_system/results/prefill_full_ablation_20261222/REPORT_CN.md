# Prefill完整G→N→A→V：64核六长度消融

2026-12-22。独立分支 `research/amx-kda-prefill-full-ablation-20261222`，计算与采样源码提交 `028ada7ae83291b4f25d35fb3327cbb05980d5f8`。全部构建、功能检查、实验及结果复算均在AMX Docker中执行。

## 结果

固定 **P64物理核预算 / B1 / H32 / D128**，L=1024/2048/4096/8192/16384/32768。**G→V直接收益2.692–3.075×，三个设计增量在六长度上均为正；全部72个实际pair均为正。**

| 输入长度 | G→N | N→A | A→V | G→V直接总收益 |
|---|---:|---:|---:|---:|
| 1k | 1.556× | 1.747× | 1.204× | **3.075×** |
| 2k | 1.420× | 1.606× | 1.226× | **2.743×** |
| 4k | 1.352× | 1.655× | 1.273× | **2.845×** |
| 8k | 1.289× | 1.735× | 1.267× | **2.799×** |
| 16k | 1.333× | 1.620× | 1.286× | **2.772×** |
| 32k | 1.333× | 1.528× | 1.298× | **2.692×** |

三步的加速比范围分别为 **1.289–1.556×、1.528–1.747×、1.204–1.298×**。N→A仍是最大的增量；A→V额外降低延迟约16.95%–22.94%。这支持“算法/dataflow改造 → 单核微架构协同 → value多核并行”的呈现。没有把三步比值相乘作为总收益，也不把旧4k结果拼进本轮。

完整kernel latency，单位ms：

| 输入长度 | G | N | A | V |
|---|---:|---:|---:|---:|
| 1k | 3.081 | 2.057 | 1.263 | 0.996 |
| 2k | 5.661 | 4.068 | 2.448 | 1.981 |
| 4k | 11.059 | 8.351 | 4.970 | 3.832 |
| 8k | 22.017 | 17.141 | 9.761 | 7.746 |
| 16k | 46.890 | 34.757 | 21.127 | 16.634 |
| 32k | 92.359 | 69.109 | 44.666 | 34.689 |

本表latency为各variant所有主调用的独立中位数；上表speedup为每条直接边三个配对比值的中位数，两种统计不同，不能直接用本表相除解释上表。需要对应的实际baseline/candidate时钟时，使用 `representative_pairs.csv`：每条边取中位速度比所属的同一pair。baseline为前后两次baseline调用的平均值。

## 节点与实现边界

| 节点 | 配置 | 设计边界 |
|---|---|---|
| G | canonical GPU-flow V7 / C64 | CPU/AMX上的原GPU式staged流程，保留inverse、U/Z recompute、state snapshots及独立output |
| N | C64/W1/flags4 / RV128 | 一worker独占head，时间轴串行、直接残差三角求解、即时readout/state update；正常SIMD/AMX、持久workspace和共同incoming合并 |
| A | C32/W8/flags3 / RV128 | 同一算法/executor，加寄存器组织、operand生成/转换/布局协同与C/W调整 |
| V | C32/W8/flags3 / private pv2 / RV64 | 延续A的全部策略，只按value/state行切成两片；两个worker各自prepare，消费各自片 |

N/A/V每chunk均三次BRGEMM。N→A不包含BRGEMM合并差异；C32同时改变块内工作量和state维护频率，因此第二步是完整优化包的收益，不是相同FLOPs下单纯的硬件效率比。

V通过新增 `kda_prefill_ablation.run_value_out/audit_value_out` 接入同一模板executor和 `prefill_core.inc`，避免混入production wrapper的动态CPU/domain排序。production数学与默认配置未修改。RV128→RV64所需的solve和矩阵形状变化属于value分片的实现。V使用私有preparation，没有共享preparation或head/window-local barrier；正常64-worker入口与结束同步始终计时。

## 物理核与任务分配

使用48–79、88–119两个物理组，各32个计算核，预留全部SMT兄弟，worker一核绑定、编号按物理组交错。

- N/A的32个head owner在两个组各16；有64个worker的公共入口，实际head计算使用32个worker。
- V中tid=h与tid=h+32分别消费head h的两半value/state。原A owner的位置保留，两片同物理组；64worker全部工作，两个组各32。
- audit核对实际CPU、单核mask、C/flags、task/chunk覆盖、两片rank/RV与同组配对；每长度通过。G后的N audit只检查公共team绑定，不替代G的任务计数。

不能把N/A描述为64个核全部执行head计算。

## 输入与采样

一次模型加载，对六个长度各发送一次真实S2请求，捕获首个KDA层投影/conv后的实际输入；模型退出并清理IPC后，一个回放进程顺序完成六长度。runtime本身还有8条startup forward trace，与6个目标capture request分开记录，不计入216个kernel主样本。

每长度直接测G→N、N→A、A→V和G→V，各3组A/C/A、每臂1次。总计216主样本/72pair。没有额外模型加载、多block、重复矩阵或A/A自动扩测。

每臂在kernel时钟外覆盖同一持久QKV/gate/beta/prefix buffer并重置相同state；不重复创建大块输入tensor/storage。主时钟是完整C++ `run_out` body，包含公共output初始化、完整recurrence和正常派发/结束同步；排除Python/C10、上游conv/gate/prefix、输入刷新和state reset。G使用上游chunk64 FP32顺序累加prefix，排除该上游准备，与此前recurrence边界一致。本轮采用正常prefill协议，没有套用decode cold_all。

六份真实capture已移至AMX `inputs/fixtures/prefill_full_l*.pt`，标识在 `capture_manifest.json`；原run路径保留symlink。大.pt和.so按现行规则留在AMX ignored目录。后续可直接使用 `replay_config.json` 复用捕获，零新模型加载。

## 正确性、工程与恢复验收

- G新计时入口与canonical G输出/state逐位一致；A与production private pv1、V与production private pv2逐位一致。
- A/V输出和完整canonical state在六长度全部逐位一致；新N合并与旧N未合并路径逐位一致。
- 新V额外覆盖部分chunk、不等长请求、inactive/empty slot及非零state，均与A逐位一致。
- G/native跨算法输出NRMS最大0.0029951、完整state NRMS最大0.0009907，均finite并满足采样前既定NRMS≤0.02。
- 216次主调用逐次核对各自输出和完整state；native/G持久workspace与G initialized bytes在主区间增长均为0。
- 新库只构建到 `build/native/prefill_full_ablation/kda_head_reuse_20261202`。SHA256为 `27a3c65653d409b0eb2731d8d7c555c8d8d1e37e0334ad8473941ffb7329bfc0`，原canonical private、此前split和G二进制哈希全部保持。
- wrapper退出0，恢复complete=true、errors=[]、affinity_mismatches=[]，helper已移除。环境记录保留不可迁移kernel线程/IRQ的限制。
- Docker内复算全部pair/summary，核对源码/二进制/捕获哈希、worker mapping、capture进程清理和恢复，见 `verification.json`。

## 波动与可引用范围

| 输入长度 | G→V三pair范围 | 本长度四边最大A/A差异 |
|---|---:|---:|
| 1k | 3.067–3.293× | 12.45% |
| 2k | 2.735–2.883× | 3.81% |
| 4k | 2.829–2.858× | 6.39% |
| 8k | 2.787–2.891× | 4.44% |
| 16k | 2.721–2.974× | 4.31% |
| 32k | 2.661–3.047× | 4.92% |

1k的最大A/A为12.45%，其中A→V也达到10.97%；32k的六个V主样本为30.242–35.412ms，G→V三个pair为2.661–3.047×。全部样本保留，没有删点、改门禁或自动重跑。报告中位数及实际范围，不将小幅跨长度/跨轮变化当作独立设计的因果收益；本轮未量缓存miss、频率或派发机制来解释波动。

这是固定P64/B1的真实首个KDA层输入、recurrence kernel层面的长度消融；不是layer/model收益或尾延迟结论，也不替代最新N边界下的内部三模块消融。

## 保存与复现

各长度 `l*/samples.jsonl/pairs.json/summary.*/functional.json/worker_audits.json/provenance.json` 保留全量主样本与验证。根目录 `by_length.csv`、`representative_pairs.csv` 为直接使用的表，`raw_context.tar.gz` 保存捕获服务trace/status、隔离snapshot/audit/events/ready/restored、wrapper/helper日志及复算脚本；哈希见manifest。

构建仅选private库并指定独立输出目录，在Docker内执行：

```sh
/opt/.venv/bin/python research/kda_system/native/build.py \
  --only kda_head_reuse_20261202 \
  --output-root /workspace/research/kda_system/build/native/prefill_full_ablation
```

在AMX宿主机发起一次现有捕获回放，输出目录必须不存在：

```sh
bash research/kda_system/bench/run_isolated.sh \
  research/kda_system/results/prefill_full_ablation_20261222/replay_config.json \
  research/kda_system/build/runs/prefill_full_ablation_reproduce \
  64 1800 prefill_ablation interleaved
```

`config.json` 是本轮实际执行的首次capture配置；`replay_config.json` 是复用六份capture的配置。采样完成后，仅补充了父进程在已有capture_paths时跳过模型捕获的条件（提交 `56857f9013dad29b7c8ba72dba4b93cbfd6f09ce`）；Docker入口检查确认直接选择P64回放子进程，零模型加载、零性能样本，见 `replay_route_check.json`。计算实现、二进制和本轮测量保持原标识。本轮问题已由24条直接边回答，保存后停止。
