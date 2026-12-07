# Kimi KDA 短卷积的 CPU 工程实现

## 定位

短卷积是 Kimi 训练后 KDA block 的必要运算；其实现需要保持模型语义并避免掩盖 KDA recurrence core 的收益。本项目把它归为高效 baseline 的工程实现，不把短卷积的做法或加速比写作论文贡献。完整研究目标是 `RadixLinearAttention.forward` 内的 backend graph：短卷积、KDA 输入准备、recurrence core 和状态/输出衔接。论文中的 graph 对照应让两臂使用相同的高效短卷积、输入投影和 MoE，在 graph 边界配对计时，并按固定七指标报告真实的 layer 与 E2E 收益。

原 SGLang GPU prefill 调用 Triton causal depthwise convolution；A3B 已把 QKV 合成一次调用，GPU kernel 使用 FP32 累加并做 SiLU。AMX 机器上的早期 CPU 路径是为了保持训练好的 FP32 卷积权重而写的正确性桥：每个序列扩展 FP32 history、调用 PyTorch grouped `conv1d`、激活、转回 BF16 并写状态。这个桥是基本硬件和精度适配，慢的主要原因是重复分组调用、类型转换与临时张量，不能归结为“照抄 GPU kernel”。从桥到直接 W4 执行主要是高效 CPU baseline 的工程完善。

## 固定语义与真实布局

| 模型与边界 | window | 每层调用 | 逻辑通道 | 输入布局 | 持久卷积状态 |
|---|---:|---:|---:|---|---|
| Kimi-Linear-48B-A3B-Instruct KDA layer | 4 | packed QKV 一次 | 12,288 | token/row stride 12,576，逻辑宽 12,288 | BF16，真实 serving 中 `[slots,C,3]` 连续 |
| moonshotai/Kimi-K3 dense decoder layer 0 | 4 | Q/K/V 各一次 | 每次 12,288 | 连续通道 | FP32（所用训练层 replay） |

两份 checkpoint 的窗口都是 4，因此不需要因模型名切换四点公式；需要区分的是调用次数、padding、状态 dtype、token 数和 batch。权重保持训练所得的 FP32，激活为 BF16，四点乘加走 AVX-512 的 FP32 路径；不把权重降为 BF16 来迁就 AMX。四点逐通道卷积没有矩阵乘法式的通道复用，AMX tile 不适合这个算子。

真实 A3B serving 的状态 stride 是 `(36864,3,1)`。早先独立 decode 算子测试用了转置状态，stride(1)=1；那条 AVX-512 快路径在 serving 中不会命中。通过 model-level smoke 发现布局差异后，专门增加了处理 channel 内三个交错 tap 的 v5 路径。旧转置布局的算子加速比只保留作实现探索记录，不用于 serving 收益声明。

## 最终采用的路径

- **Prefill：**沿用通过训练模型校验的直接 W4 CPU 路径。按序列边界读取四个因果 tap，在连续通道上计算 FP32 结果，并保留 FP32 SiLU 后转 BF16；只捕获短的初始历史，不构造每个序列的完整 FP32 拼接张量。A3B 的 padded stride 直接读取，K3 的三次独立调用使用同一算子。短的 padded prefill 使用 1-token grain，其他 prefill 按 token 数分配约 64 个 worker。
- **Decode：**在同一段 channel 工作内读取三个历史 tap、做四点 FP32 乘加、并移位写回状态。真实 `[slots,C,3]` BF16 状态由 v5 使用 AVX-512 gather/scatter 处理，避免 FP32 history 分配/拷贝和串行状态写回；FP32 状态用同一融合算子的标量模式。若状态按 channel 连续存放，则保留 v4 直接向量路径。两者都保持 FP32 SiLU 与 BF16 输出转换。
- **运行参数：**真实 interleaved BF16 状态 B1–B7 用串行 channel grain，B8 用 256-channel grain。B1/B4/B7/B8 均在真实布局单进程扫参，并由三次独立进程确认；B5/B6 是相邻 batch 的内插选择。FP32 interleaved B4 用串行标量模式。非 W4 或其它状态布局回退到正确性路径并记录 fallback。
- **部署：**`final_runtime.py` 验证并加载直接 prefill、v4 channel-contiguous decode 和 v5 interleaved decode 的源码/二进制 SHA256 receipts。`common_conv_serving_runtime.py` 在 tuned GPU-flow CPU port 与 final AMX core 两臂启用同一短卷积。所有构建、测试与实验都在 `amx-a3b-bench` Docker 容器中执行。

对 decode，旧直接路径额外分配 `B*C*(W-1)` FP32 history，再做一轮串行 `B*C*(W-1)` 状态写回；新路径把它们合进每个 channel 的读算写。短卷积本身仍是 `O(T*C*W)` 的逐通道运算，SiLU/转换仍有成本。结构模型用于确定优化优先级，实际收益以配对时钟为准。

## 正确性与算子级证据

v5 在真实 `[slots,C,3]` 状态布局上通过 258 组语义测试，覆盖小/非 16 倍数/12,288 通道、B1/B4/B8、packed/padded 输入、bias 开关、BF16/FP32 状态、非顺序 slot 和连续四步 decode。融合标量与 AVX-512 向量模式的状态都与原直接算子逐项一致；最大绝对输出差为 0.00024414，所有输出通过预设容差。

三次独立 Docker 进程用 reference A/B 与 candidate 交错配对。reference 是上一版**直接 CPU 算子**，以下比值只代表 decode 的进一步工程优化，不能与最早 grouped-conv 正确性桥的加速比混为一谈。

| decode 形状，真实 interleaved 状态 | 旧直接算子 / v5，三进程 GM | 进程范围 | 最大绝对输出差 |
|---|---:|---:|---:|
| A3B B1，padded BF16 | 4.259× | 4.230–4.275× | 3.05e-5 |
| A3B B4，padded BF16 | 1.926× | 1.833–1.989× | 1.53e-5 |
| A3B B7，padded BF16 | 2.120× | 2.005–2.327× | 6.10e-5 |
| A3B B8，padded BF16 | 2.383× | 2.132–2.624× | 1.22e-4 |
| K3 B4，FP32 状态 | 2.003× | 1.908–2.133× | 1.22e-4 |

B4/B8 的 reference A/B 时钟分离曾分别达到 15.6%/22.9%，因此算子倍率不能直接外推到 layer/E2E。真实 serving 必须继续保留同一次模型加载内的 A/B、实际 forward 形状、输出 ID 和七指标核对。早期 B4/B8 六 cohort smoke 使用旧直接 decode 算子，因此只证明模型接线，不能作为 v5 serving 收益证据。`a3b_common_conv_v3` 虽完成采集，但首个 reference arm 有预热偏差，B8 又出现调度差异，故其 1.117× prefill-layer 比值不作为最终结果。最终以 `a3b_common_conv_warm_v4` 为准：每个计时 case、每个 arm 先运行同形状 8-token 预热，逐 forward 审计 20 层 dispatch、实际执行几何和生成 token ID，再对同一次模型加载内的 reference A/B 与 core-only 配对。

曾测试 channel tile 与 AVX-512 prefill 变体；独立进程复测中 K3 chat 与 ragged 分别只有 0.874×、0.819×，A3B prefill 多数约在 0.97–1.04×。该变体没有进入最终 prefill。早先 CPU 正确性桥到直接 prefill 的 A3B B4 4096-token 算子 pilot 为 211.36→43.03 ms（4.91×）；这是合成算子时钟。此前 A3B 四臂 serving 中，卷积单独变化的 prefill-KDA-layer 为 1.456×（17/18 形状匹配 cell），joint core+conv 为 1.548×（18/18）；卷积单独变化的 e2e-total 在全部实际服务 cell 为 1.204×。这些历史结果只留在工程 artifact，不进入论文。

## 归因边界

旧 CPU 正确性桥在独立的 A3B B4 prefill 诊断中占 layer 1 的约 51%–52%，当时 KDA recurrence core 约 4%。卷积提速可降低 layer 总时钟，但不能保证 core 的 2× 变成同等量级的 layer 或 E2E 收益：把旧卷积耗时按约 4.8× 缩短时，简单 Amdahl 估算 core 占比只由约 4% 升到约 6%–7%，core 再 2× 的整层收益仍只有几个百分点。真实 layer 比值还受投影、MoE、缓存、调度和输出路径影响，必须用两臂共享最终卷积的复测报告，不能把卷积单独收益归给 core。

## 共享短卷积后的 KDA core、layer 与 serving 复测

以下比值只比较 tuned GPU-flow CPU port 与 final AMX KDA core；两臂共享上述直接 W4 prefill 和 v5 decode 短卷积。因此这不是短卷积的收益，也不能把 layer/E2E 的全部差异直接归因于 core。正式 A3B campaign 是 `a3b_common_conv_warm_v4`：六种冻结负载、每种三次独立模型加载，计时前共执行 54 次同形状 8-token 预热，另有六组 B4 插桩诊断。reference A/B 的输出 ID 在 57/57 请求中一致，candidate 与 reference A 的完整生成序列在 24/57 请求中一致。

| 固定指标 | A3B：五种完整合格负载，15/18 cell | K3：训练层 replay |
|---|---:|---:|
| prefill-kernel | 1.9918× | 3.166× |
| prefill-KDA-layer | 1.0428× | 1.037× |
| e2e-prefill | 1.0278× | N/A |
| decode-kernel | 1.2175× | 1.164× |
| decode-KDA-layer | 1.0390× | 1.003× |
| e2e-decode | 1.0464× | N/A |
| e2e-total | 1.0348× | N/A |

A3B 的完整合格负载为 S_B1、M_B1、L_B1、M_B4_equal、M_B4_ragged。B8 有两轮 reference A/B 的实际 decode-forward 调度不一致（出现 128 与 254 次 forward 路径），几何不匹配，因此不计算六负载完整矩阵 GM。包括 B8 的六负载 as-served E2E 描述值是 prefill 1.0796×、decode 1.0205×、total 1.0358×，其中调度变化会影响比值。预热前的 v3 计时不作最终证据。事后 A/A ≤5% 敏感性筛选使 prefill-layer 从 1.0428× 变为 1.0215×（11/15 cell），decode-kernel 从 1.2175× 变为 1.1526×（12/15），e2e-total 的 15/15 cell 保持 1.0348×。该筛选只用于描述不确定性，不替代主表。

独立 B4 插桩中，优化后短卷积仍占 prefill layer 的 16.7%–19.2%，KDA core 占 6.1%–8.0%。只替换 core 并固定其余分项的 Amdahl 预测为 1.037–1.049× layer，与主表的约 1.043× 同一量级。decode 中短卷积占 5.9%–6.2%，core 占 2.9%–3.1%；直接 Amdahl 预测只有 1.004–1.006×，实测 decode-layer 1.039× 还受其它层级/运行变化影响。即使继续减少短卷积成本，core 在整层中占比仍小，不能仅靠卷积把 2× core 收益放大为接近 2× layer 收益。

K3 的四种一层 replay 各有三次独立 Docker 进程，通过预定的 5% 整层 A/A 门槛及保存的 normalized-RMS oracle。表中 decode 是单 token 层级 replay，调用 prefill 风格的卷积，不是 K3 serving；因此没有 K3 E2E 值。完整逐负载毫秒数、范围、A/A 差异见服务器项目的 `reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4/SUMMARY.md` 与 `reports/kda_system/short_conv_support_20261127/k3_common_conv_layer/SUMMARY.md`；论文构建和旧稿归档收据分别在同一 A3B 报告目录的 `paper_receipt.json` 与 `research/kda_system/short_conv_20261127/archive_paper_report_20261127/receipt.json`。Mac 上的镜像收据和报告位于 `short_conv_support_20261127/results/`。

### A3B layer 1 的最新卷积分项 profile

另用冻结的 M_B4_equal 负载做了单层插桩：4×1,286 输入 token、各生成 128 token，实际为 2 次 prefill 和 127 次 decode forward。一个 Docker 模型进程交错运行三轮 reference A / final AMX core / reference B；3/3 轮几何一致，所有 forward 的 20 个 KDA 层均命中直接 W4 prefill 或真实 interleaved v5 decode，没有卷积回退。两臂卷积本身的计时接近。

- Prefill：基线 layer 1 为 327.79 ms，其中输入投影 20.7%、短卷积 15.7%、KDA 输入准备 12.6%、recurrence core 6.0%、MoE 32.7%。core 19.68→10.90 ms，整层 327.79→322.28 ms。固定其它分项的 core-only Amdahl 预测 1.028×，插桩配对实测 1.017×，但 reference A/B 整层差异仍有 0.8%–3.9%。无插桩正式 B4 同负载 prefill-KDA-layer 为 1.028×。
- Decode：基线 layer 1 累计 360.47 ms，其中短卷积 6.0%、core 2.9%、MoE 46.2%。core 10.48→9.01 ms，直接 Amdahl 只预测 1.004×；整层 360.47→328.32 ms 的插桩比值 1.098× 中，MoE routed experts 一项就相差 30.07 ms（整层总差 32.15 ms）。无插桩正式 B4 同负载 decode-KDA-layer 为 1.089×。AMX core 臂只有 6/12 个请求的完整生成序列与 reference 一致，因此该 MoE 时钟差异是外围执行路径的观察值，不能归给 core；未记录专家 ID，也不能断言原因完全是路由变化。

该诊断仅用于组成和归因，不替代七指标主结果；完整表和原始逐 forward 记录在 `reports/kda_system/short_conv_support_20261127/a3b_layer1_profile_v1/`，Mac 镜像的中文解读为 `short_conv_support_20261127/results/a3b_layer1_profile_v1/PROFILE_REVIEW_CN.md`。注意其中 `RadixLinearAttention.forward` 的 backend graph 不含输入投影、输出 gated norm/投影或 MoE。`GRAPH_KERNEL_AUDIT_20261127.md` 核对了这些算子的实际 CPU kernel、二级投影的真实 stride 对照，以及 graph/attention module/layer 的三个嵌套边界。现有两臂主要只替换 recurrence core，不能由此宣称完整 CPU graph 结构已被证明优于 GPU graph。

主要工程证据：`reports/kda_system/short_conv_support_20261127/{validate_interleaved_v5.json,sweep_interleaved_v5.json,confirm_interleaved_v5_r0.json,confirm_interleaved_v5_r1.json,confirm_interleaved_v5_r2.json}`。历史四臂实验在 `reports/kda_system/short_conv_20261127/a3b_factorial_v1/`；K3 一层卷积对照在 `reports/kda_system/short_conv_20261127/`，它不是完整 K3 serving。源码位于 `research/kda_system/short_conv_20261127/` 和 `research/kda_system/short_conv_support_20261127/`。

## 源码与环境收据

- Docker image：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；AMX 机器为 Xeon 6982P-C，实验采用 64 个 worker，没有 host CPU isolation。
- A3B checkpoint revision：`e1df551a447157d4658b573f9a695d57658590e9`；K3 revision：`f831ab66814297da540d832a5235f8e904f29d06`。SGLang 关键源码与 serving plugin SHA256 见 frozen campaign 的 `plan.json`、`manifest.json`。
- 原 GPU 调用及 packed QKV 依据：固定 SGLang 的 `sglang/srt/layers/attention/linear/kda_backend.py` 中 Triton causal convolution 导入与 `_convolve_prefill`；FP32 累加与 SiLU 见 `sglang/kernels/ops/mamba/causal_conv1d_triton.py`。CPU 正确性桥见旧 serving plugin 的 `fp32_conv.py`。
- 直接 prefill 二进制 SHA256：`d8d229df9f850b94041efe06dca4b96428da434ec2e2b7d213dcfddb16a16cac`；interleaved v5 decode 二进制 SHA256：`1fa98d198d350bc24c9588f84f4bbfa8e1d4500c781cbb483266a63d038bc938`。两者的编译选项是 `-O3 -march=native -fopenmp`，完整源码/二进制 hash 由各自 `.cache/torch_extensions/.../receipt.json` 校验。
