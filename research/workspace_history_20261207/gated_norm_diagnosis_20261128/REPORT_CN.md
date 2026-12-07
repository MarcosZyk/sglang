# Prefill gated RMSNorm 根因诊断（2026-11-28）

## 结论

当前统一 C++ operator 的 prefill gated RMSNorm 慢，主要因为一次调用连续生成 **8 个完整大小的 FP32 临时张量**，在 CPU 上反复触发新页首次写入的 minor page faults 和内存清零。128 维均值、rsqrt 与 sigmoid 的算术本身不是主要耗时。代码还把相同 BF16 输入转换成 FP32 两次，这是可直接消除的冗余，但单独消除只解决一小部分时间。

这是当前 CPU baseline 的实现和内存管理问题，不能当作 KDA 算法本身固有的开销，也不宜包装成 AMX 算术层面的学术贡献。RMSNorm/gate 属于逐行 reduction 与逐元素运算，合理实现应利用 CPU SIMD 与工作区/输出写入策略；AMX 的矩阵乘单元不是这里的直接瓶颈。

## 当前统一 operator 在真实 KDA layer 中的耗时

所有行均为 prefill、单个真实 layer、64 个物理核心。A3B 用 SGLang 实际服务的第 1 个 KDA decoder layer；Kimi-K3 用训练权重、图像派生的 layer0 输入和当前统一 C++ operator 构建完整 dense layer。表内时间为独立中位数，百分比为每轮配对比例的中位数，因此各列未必严格相加。

| 模型与输入 | 整层 | 统一 operator | gated RMSNorm | norm / operator | norm / 整层 |
|---|---:|---:|---:|---:|---:|
| Kimi-Linear-48B-A3B，1286 token | 103.19 ms | 48.21 ms | **19.01 ms** | 39.5% | 18.2% |
| Kimi-K3，1024 token，96 heads | 652.21 ms | 133.62 ms | **64.10 ms** | 48.5% | 9.8% |

A3B 的同轮 KDA recurrence 中位数只有 2.61 ms；短卷积 13.25 ms，gate/β 8.23 ms，输入投影 27.95 ms，输出投影 1.26 ms，MoE 25.40 ms。K3 完整层的输入归一化和投影为 64.09 ms，输出投影 15.04 ms，残差和 MLP 442.25 ms。K3 单独调用统一 operator 的 7 轮采样中，norm 为 60.62 ms、recurrence 为 4.55 ms；与完整层的采样边界不同，不把这些数字相加。

A3B 的 6 条正式 trace 全是 `EXTEND`、每条 1286 token，decode 未插桩；输出 token 哈希在六轮间一致。K3 当前统一 operator 的输出对独立 layer 参考 norm 的 normalized RMS error 为 0.000161，完整层对训练模型 oracle 为 0.00379，均为有限值。两种模型的源数据和逐轮耗时见下方文件。

## 为什么慢：逐步归因

[kda_unified_v2.cpp](../short_conv_support_20261127/unified_operator_20261128/kda_unified_v2.cpp) 的 `output_norm_stage` 依次分配：`xf`、重复转换的 `xf2`、`sq`、`normalized`、乘 weight 后的张量、FP32 gate、sigmoid 结果、最终乘法结果。输出 BF16 还需要单独分配；小的 mean/rsqrt 张量不构成主要数据量。

| 用于逐步诊断的真实输入 | 每个完整 FP32 张量 | 8 个张量 | 当前表达式每次调用的 minor faults | 每个完整张量步骤的中位耗时 | mean / rsqrt |
|---|---:|---:|---:|---:|---:|
| A3B 实际 KDA norm 捕获，2048×32×128 | 32 MiB | 256 MiB | 65,544 | 约 3.1–3.5 ms，约 8,193 faults | 0.49 / 0.15 ms |
| K3 layer0，1024×96×128 | 48 MiB | 384 MiB | 98,312 | 约 3.7–4.3 ms，约 12,289 faults | 0.41 / 0.13 ms |

65,544 ≈ 8×(32 MiB / 4 KiB)，98,312 ≈ 8×(48 MiB / 4 KiB)；两者都只比页数多 8。没有 major page faults，因此这里不是磁盘换页。计时与缺页数同时落在新建完整 FP32 张量的操作上，表明开销来自分配后的页首次写入和多次全张量扫描，而不是 128 维归一化公式的复杂度。

做了两个保持输出逐元素完全一致的受控改动。每组预热 2 次，再随机轮换 11 轮；这只是独立 norm 诊断，未集成到正式 operator。

| 真实 norm 输入 | 原式 A / B | 复用一次 FP32 输入转换 | 预分配工作区并继续运行相同 ATen 算术 | 原式 → 工作区 minor faults |
|---|---:|---:|---:|---:|
| A3B，2048 token | 41.03 / 40.05 ms | 35.98 ms | 3.07 ms | 65,544 → 0 |
| K3，1024 token | 57.83 / 57.28 ms | 50.62 ms | 3.16 ms | 98,312 → 0 |

单独去掉第二次 BF16→FP32 转换节省约 4–7 ms；其余约 80% 以上的原式时间与大型临时张量的分配、首次写入和多次读写有关。预分配对照分别常驻约 269 MB 和 404 MB 工作区，工作区首次建立与预触页没有计入表中的调用时间。因此 **3 ms 是根因对照，不是当前统一 operator 的已实现性能，也不能直接推广为整层收益**。真正落地时应优先考虑用 AVX-512 实现逐行融合，保留 BF16 输入/输出和 FP32 统计与乘法语义，避免这 8 次整张量物化；工作区复用可作受控过渡方案。

## 方法与限制

- Docker 镜像 digest：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；统一 C++ 源 SHA256：`90f198f39325e1071b2cec04f6a845e5c60ea2db0dd06c62db0f556364337914`；二进制 SHA256：`4b54e2a3da5a99cdfdac7be3d3260d289d09dd53388fe02d5aec3ff3633f4c45`。
- A3B 模型 revision `e1df551a447157d4658b573f9a695d57658590e9`；K3 revision `f831ab66814297da540d832a5235f8e904f29d06`。A3B 层计时为 2 次预热加 6 次正式请求；K3 完整层为 2 次预热加 5 次正式采样。
- A3B 独立 norm 实验沿用之前从真实服务捕获的 **2048 token** 输入，捕获文件未记录 layer id；A3B 本次完整层实验为当前 operator 第 1 个 KDA layer 的 **1286 token**。两者用于不同计时边界，不能把 40 ms 当成本次 1286-token 整层中的 norm 时间。
- 宿主 CPU 未独占。A3B 本次整层为 95.24–109.23 ms，norm 为 18.09–20.14 ms；此前另一轮同形状整层约 72.27 ms、norm 17.96 ms。整层分母受环境和其它阶段波动影响，norm 的绝对耗时更稳定。K3 完整层 632.34–661.69 ms，norm 61.41–66.33 ms。
- 本次不做收益对比或 decode 性能采样；没有可报告的七项收益指标。A3B serving 为完成请求会执行 decode forward，但新的插桩入口在 `EXTEND` 之外立即返回，交付 trace 中没有 decode 行。

## 原始数据

- [A3B 当前统一 operator 的 prefill layer trace](./a3b_prefill_layer/layer_trace.jsonl) 和 [运行状态](./a3b_prefill_layer/status.json)
- [K3 当前统一 operator 与完整 layer 采样](./k3_unified_layer.json)
- [A3B 真实 norm 输入的逐步计时与对照](./a3b_norm.json)
- [K3 真实 norm 输入的逐步计时与对照](./k3_norm.json)
