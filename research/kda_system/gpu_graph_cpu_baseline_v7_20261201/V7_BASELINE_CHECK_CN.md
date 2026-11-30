# GPU-flow baseline V7：归一化 AVX-512 核查

## 核查结论

V6 baseline 的 Q/K 平方和不是 AMX candidate 曾有的标量求和链。它调用 ATen `map_reduce_all<BF16>`；实际机器码对 128 维 BF16 使用 `vpmovzxwd`、ZMM `vfmadd*ps` 和 ZMM 水平归约。故无需重写平方和，也不能把它当作 AMX redesign 收益。

V6 的每个 token/head 在求出 norm 后，用标量循环执行 FP32 缩放和 BF16 写回；机器码为逐元素 `vmulss` 与软件 BF16 round/store。V7 保留原来的平方和、Q/K 两个 GPU-flow 阶段、C64 和 BF16 中间结果，仅将缩放和 round/store 改为 16 路 AVX-512。V7 机器码已确认 `vcvtneps2bf16`，属于 CPU baseline 的基础实现适配。

## 正确性

V7 与冻结 V6 在 6 个有限值用例中输出及最终 state **逐位一致**：训练后 A3B layer 0 的两次连续 4K、17-token 小尾块、safe gate ragged、513-token A3B regular/safe、多个 sequence 的尾块。统一 operator 的 7 用例验证还包括 decode B1/A3B；V7 baseline 相对原 V6 完整图的输出及 state 均逐位一致。

## 8K 形状探索性计时

形状为 B=1、H=32、D=128，连续两次 4K，三次独立 Docker 进程，每次 11 个随机 A/A 窗口。以下阶段时间来自 V6/V7 自带插桩，仅用于归因；两次调用合计。

| 进程 | Q norm V6→V7 | K norm V6→V7 | core V6→V7 中位数 | V6/V7 A/A 最大偏差 |
|---:|---:|---:|---:|---:|
| 0 | 0.642→0.495 ms | 0.593→0.522 ms | 26.848→25.353 ms | 18.07% / 25.63% |
| 1 | 0.553→0.493 ms | 0.625→0.550 ms | 26.843→27.952 ms | 20.10% / 20.39% |
| 2 | 0.619→0.499 ms | 0.611→0.530 ms | 25.474→25.116 ms | 5.56% / 8.26% |

Q/K 阶段的方向一致，绝对改进约 0.14–0.22 ms；整个 core 的差别远小于主机抖动，不能报正式加速比。两个 arm 的 A/A 最大偏差都超过既定 5% 门槛。

历史固定 baseline 仍是 V6 的提交 `5938e4cc27`；V7 是带有同图、同数值输出的 CPU 实现修订版。后续与 AMX candidate 比较应明确使用 V7 或 V6，不混用旧实验数字。

复现：[V7 源码](kda_gpu_port_v7.cpp)、[构建](build_v7.py)、[验证](validate_v7.py)、[采样](bench_v7_2x4k.py)、[汇总](analyze_v7.py)、[原始记录](evidence)。
