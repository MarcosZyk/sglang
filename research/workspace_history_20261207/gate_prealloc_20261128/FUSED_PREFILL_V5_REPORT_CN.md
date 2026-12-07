# v5：短卷积内融合 SiLU 与 BF16 写出

## 七指标状态

本轮只验证 prefill 修复及层级插桩诊断。A3B 为真实 SGLang decoder layer1，B1/1,286 tokens；K3 为真实权重 dense layer0，B1/1,024 tokens 的单层 harness。A3B v4/v5 各有 6 次正式采样，但分属不同模型进程，**没有配对 A/A 收益比**；K3 在一个进程中交错采样 5 对完整层，仍未达到正式多进程收益实验口径。

| 固定指标 | A3B v4 → v5 中位数 | K3 v4 → v5 中位数 |
|---|---:|---:|
| prefill-kernel（recurrence core） | 2.71 → 2.84 ms；配对收益 N/A | 4.09 → 3.62 ms；core 源码未变，波动不归因于本修复 |
| prefill-KDA-layer（完整层） | 43.11 → 36.95 ms；配对收益 N/A | 533.03 → 519.90 ms；单进程 5 对 GM 1.046×，范围 0.962–1.204× |
| e2e-prefill | N/A：未跑无插桩请求收益实验 | N/A：单层 harness |
| decode-kernel | N/A：未采样 decode | N/A：未采样 decode |
| decode-KDA-layer | N/A：未采样 decode | N/A：未采样 decode |
| e2e-decode | N/A：未采样 decode | N/A：未采样 decode |
| e2e-total | N/A：未跑无插桩请求收益实验 | N/A：单层 harness |

## 实现改变

v5 仅把统一 operator 的 prefill 卷积调用从 `kda_short_conv::prefill` 切换为 `kda_short_conv_fused_v2::prefill`；gate/β、recurrence、gated RMSNorm 和 decode 仍沿用 v4。Python 侧仍只调用一次统一 C++ operator。

新卷积对每个 token、每个通道完成四点 FP32 乘加后，立即以 `x/(1+exp(-x))` 计算 SiLU，舍入并写到独立 BF16 输出。卷积状态仍保存最后三个**原始输入**，不覆盖输入张量，因为后续 token 需要读取它。W4 主路径使用 AVX-512 BF16→FP32 装载和 ATen 的 FP32 向量 exp；序列边界及其它窗口使用标量路径。旧实现先生成完整 FP32 `[T,C]`，然后单独调用 ATen `silu_` 和 BF16 转换。v5 删除这块中间张量：A3B 该张量为 60.28 MiB，K3 为 144 MiB；减少了对它的完整写读。短卷积仍是高效 CPU baseline 的工程实现，不作为 AMX KDA-core 学术贡献。

## 正确性

- 独立卷积对照：A3B padded B1、K3 FP32 状态 B1、B2 prefix、W3 的输出和卷积状态均与 v4 直接卷积逐位一致。v2 修正了初版 SiLU 运算顺序导致的极少数 BF16 舍入位差异。
- 统一 operator 的 10 个 prefill case 覆盖两种 recurrence core、A3B B1/B4、prefix 和 W3/W4；输出、卷积状态、KDA 状态与分阶段参考实现逐位一致。
- 真实 K3 权重的 v4/v5 operator 输出、卷积状态和 KDA 状态逐位一致，5 对完整层输出也逐位相同；完整层对独立 oracle 的 normalized RMS error 为 0.00379。
- A3B 真实服务的 6 条正式 trace 均为 `EXTEND`，选定 layer 每条调用一次 operator，没有 decode trace。六次输出 token 哈希均与 v4 的六次结果一致。

## 最新耗时分解

| 阶段 | A3B v4 → v5 ms | K3 完整层 v4 → v5 ms |
|---|---:|---:|
| 完整 layer | 43.11 → **36.95** | 533.03 → **519.90** |
| KDA attention / 输入投影后统一 operator | 17.93 → 10.63 / 12.58 → **5.45** | 40.61 → **17.79**（operator） |
| **短卷积** | **8.37 → 1.27** | **27.74 → 5.91** |
| gate / β | 0.44 → 0.41 | 1.28 → 1.23 |
| recurrence core | 2.71 → 2.84 | 4.09 → 3.62 |
| gated RMSNorm | 1.07 → 0.72 | 3.05 → 2.98 |
| MoE / 残差与 MLP | 25.16 → 25.11（A3B MoE） | 395.90 → 400.56（K3 harness） |

K3 的 5 对完整层窗口：短卷积配对 GM **4.41×**（3.76–4.98×），统一 operator **2.20×**（1.96–2.48×），完整层 **1.046×**（0.962–1.204×）。A3B 最新层中位数范围 34.23–61.12 ms；两轮输入投影各出现约 22–27 ms 的离群值，MoE 稳定在约 25 ms。v5 的 A3B operator 内，recurrence core 已成为最大分项（约占 operator 53%）；短卷积约占 24%，约占完整层 3.5%。K3 的 MLP activation 仍由当前单层 harness 的 PyTorch 运算主导，不能外推为 K3 serving 瓶颈。

上述阶段各自取中位数，百分比和比值必须从同一轮的配对时钟计算。宿主 CPU 不独占；A3B 跨进程的 layer 变化仅用于定位，不是正式七指标收益声明。

## 凭据

Docker 镜像 digest `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。融合卷积源码 SHA256 `c468e5ce5c9ab03d493405f5bc2cb7611fdeaefecb54f10beb15bb81cebac8d6`、二进制 `d74456353f145933eaf19befff6df5d41b5fc10141892e8d8cc6e40546a6694a`；统一 v5 源码 `c9a7a7d42e93c6fd32f8542ae93c26ff1730b401d4b91c0edea7d91f883d6f20`、二进制 `87df17deed68950e3d315988b821a36cfffd14a1d2cf8b310b57b0a08346658b`。

原始数据：[独立卷积配对](fused_conv_v2/pilot.json)、[v5 operator 校验](validation_v5_final.json)、[A3B trace](a3b_prefill_layer_v5/layer_trace.jsonl)、[A3B 运行状态](a3b_prefill_layer_v5/status.json)、[K3 配对窗口](k3_layer_paired_v5.json)。v4 阶段数据见 [前轮 breakdown](LATENCY_BREAKDOWN_CN.md)。
