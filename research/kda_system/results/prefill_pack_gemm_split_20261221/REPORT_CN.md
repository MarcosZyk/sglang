# Prefill operand / BRGEMM 拆分收益

2026-12-21，独立分支 `research/amx-kda-prefill-pack-gemm-split-20261221`，测量源码提交 `8c7da2cfd04b80a3b877cea781fb211fa1950e4c`。所有构建、功能验证与采样均在AMX Docker内执行。

## 结论

**原第二模块的主要收益来自operand生成、BF16转换与布局处理，单独合并incoming BRGEMM没有稳定正收益。**

固定P64/B1/L4096/H32/D128，寄存器模块保持开启：

- 在原R→RP的C64/W1位置，仅operand优化为 **1.265× / 降延迟20.95%**，仅合并BRGEMM为 **1.005× / 0.45%**；合并已开启后再加入operand优化仍为 **1.258× / 20.53%**。
- 在完整A的C32/W8位置，仅operand优化为 **1.357× / 降延迟26.29%**，仅合并BRGEMM为 **0.974× / −2.63%**；合并已开启后再加入operand优化仍为 **1.341× / 25.45%**。
- 两者同时开启分别为 **1.259× / 20.60%**、**1.347× / 25.75%**，与仅operand优化的整体收益接近。没有通过跨边相减精确分账，也没有将独立比值相乘。

因此，此前将“减少BRGEMM调用”列为已证实主要收益来源的表述应修正。矩阵合并是通用手段，在本负载上不能独立解释此前约20%–28%的第二模块收益；CPU相关设计应聚焦vector→AMX operand的生成、精度转换、转置及布局协同。

## 直接测量

| 配置 | 直接增量 | baseline→candidate/ms | 配对加速比 | 延迟降低 |
|---|---|---:|---:|---:|
| C64/W1 | 仅合并BRGEMM | 6.732→6.701 | 1.005× | 0.45% |
| C64/W1 | 合并后再加operand优化 | 6.673→5.303 | 1.258× | 20.53% |
| C64/W1 | 仅operand优化 | 6.542→5.172 | 1.265× | 20.95% |
| C64/W1 | 两者同时开启 | 6.542→5.194 | 1.259× | 20.60% |
| C32/W8 | 仅合并BRGEMM | 6.878→7.059 | 0.974× | -2.63% |
| C32/W8 | 合并后再加operand优化 | 6.815→5.081 | 1.341× | 25.45% |
| C32/W8 | 仅operand优化 | 6.806→5.017 | 1.357× | 26.29% |
| C32/W8 | 两者同时开启 | 6.677→4.958 | 1.347× | 25.75% |

每条边3组A/C/A，每臂一次调用；每个pair的baseline为前后两次baseline调用的平均值。表中加速比取三个实际pair的中位数，延迟取该中位比值所属的同一pair，见 `representative_pairs.csv`。另保留各延迟自身中位数的 `summary.csv`，其两列不一定来自同一pair。

仅合并BRGEMM的三组速度比范围：C64为0.986–1.056×，C32为0.963–1.020×，均同时有正负方向，不能认定稳定收益；C32的−2.63%也不足以单凭三组断言普遍回退。operand四条直接边的每个pair全部为正，最低为1.217×。全轮A/A最大4.80%，原始样本全部保留，无自动重跑或删点。

## 代码如何分开

`native/prefill_core.inc` 的consume新增 `MergeIncoming` 模板参数，默认等于原 `Producer`，所以原生产调用和flags0..3保留行为。新参数只控制incoming的一次2m-row BRGEMM或两次m-row BRGEMM；prepare和所有operand处理不依赖它。

`native/prefill_ablation.inc` 仍为一个完整head一个worker、沿时间轴串行的同一executor。bit0控制寄存器模块，bit1控制operand模块，新增mask4反转默认merge=operand关系。实验中寄存器保持开启：

| flags | Operand优化 | Incoming合并 | 配置 |
|---:|---|---|---|
| 1 | 关闭 | 关闭 | R / A_off |
| 5 | 关闭 | 开启 | R_merge / A_merge |
| 7 | 开启 | 关闭 | R_pack / A_pack |
| 3 | 开启 | 开启 | RP / A |

N中的p.rb已经连续存放两组incoming operand，inter也连续；合并无需拼接buffer。四个配置均共享一份state B operand，reference配置也没有重复打包state。合并不改变FLOPs，只改变调用次数和M形状，所以减少一次调用并不自动等于更低延迟；本轮未测底层JIT/AMX tile/频率计数器，不能锁定其微小正负差异的具体来源。

## Operand模块具体优化什么

这里的“pack”是完整operand处理模块，不是单个BF16 interleave循环：

1. `kc_incoming_bf16`：生成incoming时直接写BF16 A operand，省去FP32 incoming完整materialization及后续独立转换。
2. `paired_weight`：尾部加权key生成、BF16转换与双行交错布局协同，直接写state-update的B operand。
3. `pack_state_rows`：16×16 AVX512转置后直接转换、交错写出AMX所需布局，省去独立FP32转置buffer和BF16 plain buffer。
4. `pack_b/blocked_delta`：使用向量转换、打包及块转置处理delta operand，替代分阶段中间结果处理。

这些设计针对AVX512的向量宽度、BF16转换和AMX B operand的双行交错布局，减少中间buffer的显式读写。它们使用常见的融合、转置和packing技术；架构相关性来自CPU上的具体实现和布局衔接，不宜把通用“算子融合”本身当成CPU独有贡献。

单独audit_out的活跃worker阶段中位时间支持上述方向：

| 配置 | preparation/ms | consume/ms |
|---|---:|---:|
| R | 3.139 | 2.822 |
| R_pack | 2.592 | 2.045 |
| R_merge | 3.067 | 2.759 |
| RP | 2.567 | 2.033 |
| A_off | 2.395 | 3.883 |
| A_pack | 1.657 | 2.376 |
| A_merge | 2.334 | 3.787 |
| A | 1.625 | 2.354 |

在C32/W8下，A_merge→A的preparation由2.334→1.625ms，consume由3.787→2.354ms；两侧都改善，消费阶段的operand处理变化更大。只合并BRGEMM时audit阶段变化较小。这些数值来自独立profile入口，包含phase clock，不能相加替代主C++ wall-time，也不能用与主时钟之差反推dispatch成本。没有新增阶段性能实验。

## 计时、正确性与隔离

复用上一轮真实首个KDA层捕获，不加载新模型，SHA256：
`e9a54063e86eae08e5ac2650ca08d59c5776f5ffb16c5414ab314fcf1111e8ec`。
AMX位置为 `research/kda_system/inputs/fixtures/prefill_module_l4096.pt`。

持久QKV/gate/beta buffer在每臂前覆盖相同数据并重置相同state；这些步骤在主时钟外，逐臂无大块tensor/storage分配。此study不生成prefix；原provenance通用cache_policy措辞含prefix，准确准备范围见input_refresh和源码，后续仅修正了该元数据措辞。

主时钟为完整run_out C++ body，计入验证、output清零、prepare/consume、正常派发/结束同步，排除Python/C10、conv/gate/norm、input refresh和state reset。未使用decode cold_all。

- 一个回放进程，8条直接边各3 A/C/A，72主样本、24pair全量保存。没有额外长度/核数/batch或模型加载矩阵。
- 188项功能记录通过，覆盖新增flags的部分chunk、跨chunk、strided QKV、不等长请求、slot、非零state及真实capture。相同C输出/state逐位一致，跨C满足原finite和NRMS<=0.02约定。
- 每次主调用output/state与该版本功能参考逐位一致，persistent workspace主区间增长为0。
- 64worker逐核绑定到48–79和88–119，保留全部SMT兄弟。实际32head owner，各组16；audit中的flags和chunk覆盖也复核通过。
- wrapper退出0，恢复complete=true、errors=[]、affinity_mismatches=[]。隔离原始记录中保留不可迁移kernel线程和IRQ限制，不宣称操作系统完全无扰动。
- 新.so只写 `build/native/prefill_pack_gemm_split`；原canonical .so的SHA256保持 `a9862002f71bd29b550e161dd0583142bf899fe2c28ea84a031738f119216326`。构建和采样后均复核一致。
- Docker内按全部raw samples复算pair、核对源码/新二进制哈希、实际CPU/flags及恢复记录，见 `verification.json`。

## 论文呈现及结果关系

建议将第二模块命名为“vector→AMX operand处理协同”，描述直接生成、转换/转置和布局衔接；把incoming矩阵合并单列为通用工程手段。本负载不为合并单独主张正收益。

最有说服力的对照是merge-only→both：即使先加入通用合并，operand模块在C64/W1仍降延迟20.53%，在完整A的C32/W8仍降25.45%。因此不能用“收益主要来自普通BRGEMM合并”解释这部分数据。

此前[三模块内部消融](../prefill_module_ablation_20261221/REPORT_CN.md)中的19.51%/27.74%是原组合模块的实测；本轮组合20.60%/25.75%方向和量级一致。此前[完整N→A直接收益](../prefill_flow_ablation_20261221/REPORT_CN.md)1.706×保持其原口径，本轮没有重测完整N→A。不能把本轮局部比值与旧寄存器/CW数值相乘拼成新的总收益。

这是P64/B1/L4096单负载的模块归因，不宣称其它长度、形状或硬件上BRGEMM合并也无收益。本轮问题已由直接拆分回答，未因微小merge波动追加campaign。

## 保存与复现

`samples.jsonl`、`pairs.json`、`summary.*`、`representative_pairs.csv` 保存主数据；功能、worker audit、来源及恢复记录完整保留。`raw_context.tar.gz` 压缩保存isolation snapshot/ready/events/audits/restored和helper日志，哈希见manifest。源码只保留当前共享实现，旧版本在Git；大型capture和.so按现有规则留在AMX ignored目录。

新.so用现有build.py中private recipe的相同flags与source，经torch.utils.cpp_extension.load写入独立build_directory；准确flags、source/binary哈希见build_receipt.json。仅需要构建该private库，不构建其它native库。

AMX宿主机复现命令（输出路径必须不存在）：

```bash
bash research/kda_system/bench/run_isolated.sh \
  research/kda_system/results/prefill_pack_gemm_split_20261221/config.json \
  research/kda_system/build/runs/prefill_pack_gemm_split_reproduce \
  64 600 prefill_ablation interleaved
```
