# Prefill GPU-flow CPU baseline 源码审计（2026-11-30）

## 范围与结论

对照 SGLang v0.5.23 commit `297e54fd105e974cdf401e5b4d20253a22c16f90` 的七份固定 GPU 源码，与当前真实 serving 的单入口 `kda_gpu_graph_baseline.cpp`（SHA256 `0a9fd981...`）及其调用的 `kda_gpu_port_v5.cpp`（SHA256 `ebf196a7...`）。本目录 `gpu_sources/` 是服务器已核验 Git blob 的审阅副本；原收据为服务器 `reports/kda_system/gpu_naive_port_20261111/GPU_SOURCE_RECEIPT.json`。

这是源码与算子边界审计。没有改动冻结 baseline，也没有进行新的配对性能实验。下表中的“冗余”指源码可确认的重复数据生产/转换；实际时延收益尚未测量。此前七指标的收益数值不能因本审计重标。

## 四项审计

| 问题 | GPU 固定路径 | 当前 CPU baseline | 判定 |
|---|---|---|---|
| 1. gate/β + cumsum | `kda.py:947–1144` 的 fused kernel 在寄存器中将 raw gate 转 FP32、加 bias、激活、chunk cumsum，写出**一份 FP32 prefix**；可选地同时写 FP32 sigmoid β。 | `kda_gpu_graph_baseline.cpp:155–184` 先将 raw gate 写入全尺寸 FP32 `value`，标准 gate 再写 `temporary`；`kda_gpu_port_v5.cpp:166–172` 再读取它并写全尺寸 FP32 `prefix`。β 单独 sigmoid。 | FP32 激活/前缀和一个 FP32 prefix 与 β 输出是必要的。gate 的两个完整 FP32 中间写入与 GPU 已有的融合路径不一致，属于 **baseline 可修的冗余数据流**，不是 AMX 设计收益。 |
| 2. intra 对角块 | `chunk_intra.py:925–1057`：普通 gate 的大 grid 用 `chunk_intra_token_parallel.py:104–136` 每 token 的 FP32 `tl.sum`；safe gate 大 grid 用 16×16 `tl.dot` 并在子块内求 inverse；小 grid 用 `chunk_intra.py:138–177,359–501` 的 fused 16×16 `tl.dot`。 | `kda_gpu_port_v5.cpp:174–197,237–278` 对所有情况都用逐行 `dot_row` 生成对角系数，再在 inter 回调中求 inverse。 | **普通 gate 大 grid** 与 GPU 的逐 token 归约结构相符。**小 grid** 的对角块与 GPU 的块 GEMM 原语不同；**safe gate 大 grid** 还改变了子块 inverse 的阶段位置。数学公式一致，但不能声称这些分支逐原语/逐阶段复制 GPU。FP32 `tl.dot` 映射为 CPU FP32 AVX-512/BLAS 是合理适配；不应为了形式一致而强制 BF16 AMX 降精度。 |
| 3. inter 对角块 | `chunk_intra.py:195–276` 同一个加权 K 右操作数 `b_kgt` 被 Q·K 与 K·K 两个 `tl.dot` 复用。 | `kda_gpu_port_v5.cpp:247–253` 对同一个 `kb` 连续调用两次 `Dense::mm`；`Dense::mm:35–48` 每次都重新 BF16 转换并 pack B。 | BF16 转换和给 oneDNN/CPUBlas 的首次 pack 是必要的；**第二次相同 B pack 是确定的冗余**。C64 的每个完整 chunk/head 有 6 对 inter 子块，所以是 12 次 B pack 中的 6 次重复。A3B T=1286、H32 的 20 个完整 chunk 共 3,840 次可避免的 B pack。逆矩阵合并阶段 `Dense::fp` 没有源码显式 pack；不能把库内部行为未经测量也算作重复。 |
| 4. small-grid W/U/Kg | `kda.py:1211–1233` 在 `NT×H≤256` 时同时启用 diagonal/recompute fusion；`chunk_intra.py:545–723` 在同一 Triton program 内把 inverse 子块**转 BF16 一次**，按下三角子块生成 U/W，并生成 Kg；不输出全局 inverse。 | `kda_gpu_port_v5.cpp:278–287` 在同一 chunk/head 回调里用 FP32 完整 `M` 调用 `recompute`；`203–226` 对 U、Z（对应 GPU W）各调用一次完整 BF16 GEMM，使同一 `M` 被转换两遍；Kg 对应 `Kend`。small grid 的全局 `w.inv` 缓冲被预留但不使用。 | **分支条件和 U/W/Kg 公式一致**，也未把 inverse 写到全局中间张量；CPU 不能照搬 GPU 的寄存器常驻，局部 M/scratch 与通用 pack 是合理适配。重复转换 M、FP32 `bv/bk` 整块暂存、未使用的 `w.inv` 容量属于可清理实现。完整 C64 GEMM 还计算了上三角 6/16 个已知零的子块；改为 10 个下三角子块是否更快，需将额外 GEMM 调用成本计入实测。 |

### gate 数据规模与一个死分支

A3B T=1286/H32/D128 时，一份完整 FP32 gate 为 20.09 MiB；当前标准 prefill gate 经过 `value`、`temporary`、`prefix` 三份全尺寸表示。它们已预分配并跨层复用，问题是每次调用的数据写读，不是每层 malloc。K3 T=1024/H96 时每份为 48 MiB。`value/temporary` 随后还被 gated RMSNorm 复用，因此融合 gate+cumsum 可以消除 gate 阶段流量，但不一定能直接减少整体工作区容量。

`kda_gpu_graph_baseline.cpp:252` 计算的 `owned` 在 prefill 的 `gate_stage` 中完全未使用；decode 时它恒为 false。因此 prefill 的 `prefix_lengths.gt(0).any()` 以及这整个判定是死逻辑，可直接移除，属于普通实现清理。

### 分支对应关系

对当前支持的 packed B=1 varlen 输入，CPU 的 `NT*H<=256` 与 GPU 的 `B*NT_pr*H_pr<=256` 一致。A3B H32/C64 时，T=326 为 small grid（6×32=192），T=1286 为 large grid（21×32=672）；K3 H96/C64 的 T=1024 是 large grid（16×96=1536）。所以第 2、4 项不只是边缘路径：短 prefill 会触发它们。

## 建议的 baseline 修正顺序

1. **先修不改变数学图的确定冗余。** 在冻结 V5 旁创建新的 baseline 版本：让 Q·K 与 K·K 共用一次 B pack；删除死 `owned` 判定；small-grid 复用一次 BF16 inverse 转换。保持原始 V5、原始时延和哈希不变。
2. **再处理 GPU 已有的 gate+cumsum 融合。** 在单入口 C++ operator 内直接从 raw gate 写 chunk FP32 prefix，同时写 β；确保标准/safe gate、bias、ragged 边界及自然对数/exp2 的数值误差契约。与 candidate 共用相同的前端边界，分别报告 gate/β/prefix 和 recurrent core，避免把 GPU 已有的融合计为 AMX contribution。
3. **单独验证 diagonal 与 small-grid 路径。** 对普通/安全 gate × small/large grid 建四格 branch oracle；比较 GPU 对应的系数、U/W/Kg、输出和状态。在 CPU 上比较 FP32 行归约与 16×16 FP32 BLAS 的完整调用成本，不能仅凭 GPU 使用 `tl.dot` 就断定 CPU 也应如此。
4. **重新跑公平收益。** 新版本通过 FP64 recurrence、真实 A3B/K3 输入、tails/多序列/状态延续的正确性后，按七指标合同做配对 A/A 实验。此前 V5 与 AMX 的收益保留为其对应二进制结果，不与新版本混用。

## 证据边界

现有 `validate_baseline.py` 证明统一 wrapper 与**同一 CPU core 的分阶段参考**逐位一致；冻结 core 还有独立 FP64 递推检查。这些检查证明可用性和数学正确性，但不能证明 small-grid/safe-gate 的 GPU 原语及融合路径完全相同。本报告未宣称上述清理会提升多少 latency；目前七指标均无新的收益测量。
