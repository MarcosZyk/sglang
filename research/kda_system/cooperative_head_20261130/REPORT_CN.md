# A3B prefill：head 内双核共享准备的实现与验证

## 七项正式收益指标

以下性能计时只测训练后 A3B layer0 trace 的 **recurrent core 单次算子**。新增隔离的 A3B serving 生成正确性检查，但没有测量完整 layer 或 serving 收益。因此七项正式指标按约定均为 N/A：

| prefill-kernel | prefill-KDA-layer | e2e-prefill | decode-kernel | decode-KDA-layer | e2e-decode | e2e-total |
|---|---|---|---|---|---|---|
| N/A | N/A | N/A | N/A | N/A | N/A | N/A |

以下毫秒数仅对应单个 recurrent core 算子，不能填入上表。

## 实现

从用户在 `research/amx-kda-cpu-20261130` 推送的 [方案](../cache_tuning_20261111/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md) 出发，新增隔离的 `kda_cache_team.prefill` 候选，不更改现有 serving 路由。基底为冻结的 `kda_cache_vecnorm.reference`，C32、mode8、tune447；候选沿用同样的 AVX-512 norm、`kc_incoming_bf16`、`kc_coeff_regs`、`paired_weight` 和 BF16/FP32 数值顺序。它只重排 AMX streaming graph 的并行与数据共享，没有引入 GPU-flow 的完整块逆、U/Z 重算或 state snapshot。

- Phase A：每个 chunk/head 仅生成一次 Q/K、gate、块内系数及加权 K。共享只读数据 **30.5 KiB/chunk**。
- Phase B：两个核分别持有 64 个 value 行和自己的 FP32 state，按 chunk 顺序推进。新增 32/64 行寄存器常驻三角求解，并将 BF16 输出写回向量化。
- 整次调用只进入一次 OpenMP 并行区；每 worker 的 scratch 只构造一次。team 模式用双缓冲和每窗口一次局部 spin barrier。W8 时缓冲为 **488 KiB/head，15.25 MiB/B1-H32**，在同一调用线程上复用。
- 同一代码可选择 `pv=1/2/4`、复制/共享准备、team/global 同步、W1/2/4/8 等参数。对照单独编译，避免将插桩混入计时库。

## 正确性

在 `amx-a3b-bench` Docker 内、64 个绑定物理核上，将候选与 mode8/tune447 基线对照。15 组几何覆盖 L1/16/17/32/33/64/127/256/4096/6843/8192、B2 等长与 ragged、B4 空序列与无效 slot；每组分别检查零 state 和非零续接 state。9 种参数配置共 **270 次比对，输出和最终 FP32 state 均逐位一致**。随后针对缓冲复用与连续 state 续接再做 3 个独立进程、每进程 231 次的压力测试，共 **693 次额外逐位一致**：包括 B1 4K 的 W1/W8 重复调用、B1 8K、B2 ragged、B4 无效 slot 和连续 16 次不重置 state 的 forward。team/W2 的实际 CPU 映射中，32 组双核 team 有 31 组处于同一物理域，所有 worker 均绑在单一物理核。

### 追加正确性复核（2026-12-01）

在相同的正式候选二进制（SHA256 `85f881057bade8a498284ba1432b38b22255d96d8e8973242605287e5a13599b`）上，新增三个独立进程的随机输入测试，共 **129 次输出及最终 state 逐位等于冻结 CPU reference**。覆盖 32-head 满 64 worker、C32 和 W8 的前后边界（31/32/33、255/256/257、511/512/513、1023/1024/1025 等）、非连续 Q/K、ragged batch、无效 slot、未使用 state 行、W1/W2/W8、pv2/pv4、三种输出分配模式，以及连续四次 state 续接。profile 入口与普通入口逐位一致；非法 metadata 在改写 state 之前被拒绝。此前的 963 次加本轮正式候选测试，共 **1092 次逐位比对通过**。

为避免只与共享实现的 CPU reference 相比，另对 **18 组随机输入**运行独立的 FP64、逐 token KDA recurrence。输出最大归一化 RMS 误差 **0.00308**，活跃 state 最大归一化 RMS 误差 **0.00248**；最大绝对误差分别为 **4.14×10⁻⁵** 和 **4.19×10⁻⁴**。这些是数值误差，逐位检查仍以同 BF16/FP32 算法顺序的冻结 CPU reference 为准。

针对双缓冲的跨核交接，单独编译测试专用二进制：在每个窗口 barrier 后让两个 rank 交替延迟 **250 µs** 再消费共享数据，刻意制造快核提前准备下一窗口的情况。W1/W8、H2/H32、65 至 1025 token 的 **15 次**对照仍然输出与最终 state 逐位一致。该二进制只用于时序压力测试，不能拿来计时，也没有替换正式候选。三项测试合计 **1107 次**逐位比对通过，其中 15 次来自测试专用衍生版。

证据及复现脚本：[`validate_independent.py`](validate_independent.py)、[`run_independent.sh`](run_independent.sh)、[`build_skew.py`](build_skew.py)、[`validate_skew.py`](validate_skew.py)、[`run_skew.sh`](run_skew.sh)、[`evidence/independent_rep*.json`](evidence)、[`evidence/skew_rep*.json`](evidence) 和 [测试构建记录](evidence/skew_build_receipt.json)。这些测试提高了对缓冲复用和数值计算的信心，但仍不是 ThreadSanitizer 级别的数据竞争证明。协作候选随后通过隔离测试路由接入了真实 A3B serving，默认路由未改。

### A3B 端到端生成正确性（2026-12-01）

隔离测试路由保持真实 A3B serving 的短卷积、gate/β、gated RMSNorm、投影、MoE 与 activation pool，只将超过 16 tokens 的 prefill recurrent core 切到 **pv2、team W8**；decode 沿用原 AMX core。完整 C++ KDA operator 的五组预检中，输出、卷积 state 和 KDA state 均与现有 AMX 路径逐位一致。

真实 SGLang 生成测试覆盖四个中文问答和两个固定 token 输入：短问答正确输出“红色”和快速排序的 `O(n log n)`；约 6.6K-token 长文正确找出“蓝色彗星-731”并给出自然摘要。两路的四组 chat 文本及停止原因完全相同；128/6843-token 固定输入的 **32/64 个生成 token IDs 和解码文本全部相同**。路由记录显示六个用例合计 **180 次双核 prefill operator 调用**，长输入按 4096-token chunk 运行。完整结果、生成文本及复现方式见 [端到端报告](e2e/README_CN.md)。这项检查不构成 serving 加速比证据。

## 核心算子耗时

输入为训练后 A3B layer0 Q/K/V/g/β trace；6843/8192 长度通过重复 4096-token trace 构造。B1/H32/D128、64 物理核、FP32 零初始 state，输出统一使用 `at::zeros`，activation pool 在计时前预留。每长度 3 个新进程，每进程 10 个随机顺序窗口；每窗口 baseline 和关键候选各 2 次。加速比是窗口内配对比值的中位数，再对 3 进程取几何均值。表中 wall 是 3 个进程中位耗时的中位数。

| 路径 | 4K wall / 对基线 | 6843 wall / 对基线 | 8K wall / 对基线 |
|---|---:|---:|---:|
| 单 head owner 基线 | 4.805 ms / 1.00× | 7.664 ms / 1.00× | 10.056 ms / 1.00× |
| 双核复制准备（方案 A） | 3.822 / 1.246× | 6.082 / 1.263× | 7.692 / 1.260× |
| 双核共享准备，team W2 | 3.494 / 1.375× | 5.563 / 1.367× | 7.145 / 1.395× |
| 双核共享准备，team W4 | 3.322 / 1.448× | 5.345 / 1.438× | 6.998 / 1.447× |
| **双核共享准备，team W8** | **3.261 / 1.474×** | **5.192 / 1.475×** | **6.950 / 1.454×** |
| 共享准备，全局 W4 | 5.558 / 0.871× | 9.423 / 0.811× | 12.849 / 0.794× |
| 共享准备，全局 W8 | 4.296 / 1.119× | 7.351 / 1.054× | 9.547 / 1.060× |

4K 同代码单 owner 控制为 4.582 ms / 1.050×，说明约 5% 的变化来自微实现与向量化输出写回；不能把 team/W8 的全部 1.474× 都归到并行切分。直接比较两个双核实现，team/W8 相对复制准备约快 **17%**，表明共享准备本身有实测价值。

输出分配策略控制：4K 将基线和候选同时改为 `at::empty`（activation pool 仍开启）时，基线 4.623 ms、team/W8 3.060 ms，配对 **1.478×**；收益不依赖 `at::zeros`。这不是预分配输出 tensor 的测试。

## 耗时机制与物理域对照

4K 的 observer-only worker 插桩显示，双核复制准备的所有 worker 准备时间合计约 **107.7 ms**；team/W8 降至 **70.1 ms**，消费部分约 **91.6 ms**，team 等待合计 **5.0 ms**、占 worker loop 时间 **3.0%**。4K/C32 有 128 个 chunk/head，W8 只做 16 次窗口同步及一次 head 结束同步；5.0 ms 摊到 64 个 worker 与 17 次同步，约为每 worker 每次 **4.6 µs**，其中还包括搭档负载不均的等待。共享只读数据的缓存传输落在消费阶段，未被这个等待时钟单独计量。同一插桩的 team/W2、W4 等待占比约 6.1%、4.4%；全局 W4 却为 **47%–52%**。因此全局窗口的退化主要有大量全局等待，W8 的局部窗口能摊薄同步。阶段时钟只用于归因，不能与未插桩 wall 直接相减。

方案文档认为同 L3 配对是必要条件，本次负面对照没有支持这个判断：

- 同域优先映射：31/32 team 同域。
- 相邻 OpenMP ID 映射：32/32 team 跨域，三进程配对的 cross/same 几何均值 **0.977**。
- 保持每个 head 的 rank-0 主负责核不变，仅轮换 rank-1 搭档：32/32 team 跨域，partner/same 几何均值 **0.973**。

两个跨域配置都没有变慢；2%–3% 的差距本身未通过 A/A 门槛，不能反过来宣称跨域更好。可以确认的是，**当前证据不支持把同域配对作为必须满足的优化前提**。可能的 head 分布、共享操作数与 state 页面局部性原因仍需单独隔离。

## 可信度与结论

基线 A/A 单窗口最大偏差为 4K **43.3%**、6843 **23.7%**、8K **37.6%**；empty 输出控制为 **18.2%**，搭档对照也有较大尖峰。这些均超过项目 5% 验收门槛。三进程中位配对方向一致，适合判断方案值得继续推进，**不能作为论文正式加速比**。

建议保留 **pv2、team W8** 为实验性候选；当前不修改 `selected_runtime.py` 的默认派发。原因是尚缺真实 KDA layer/e2e 收益、短序列启用阈值、B2/K3 性能退化控制以及低噪声 A/A 验收。当前 B2/B4 只完成正确性验证。全局窗口暂不建议用于 B1/H32/P64；同域强制配对也不应作为先决条件。

复现：`build.py`、`validate.py`、`bench.py`、`run_host.sh`；跨域控制为 `build_cross.py`/`build_partner.py` 与对应 benchmark。原始 JSON 以 gzip 保存，聚合结果在 [evidence](evidence)；分析脚本可直接读取压缩证据。压力复核脚本为 `stress_correctness.py`，验证覆盖当前路径但不能代替所有输入下的数据竞争证明。Docker image ID `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；冻结 `kda_cache.cpp`/helper 源码来自 `984ba78380`，向量化生成器来自 `7f5d71511c`；主候选源码 SHA256 `fb7153e496bbc77aafdbebc897ee7d60792aa42732fb73218c2d75eb576d9b47`，二进制 SHA256 `85f881057bade8a498284ba1432b38b22255d96d8e8973242605287e5a13599b`。所有计时均持有 pipeline lock，暂停并恢复 `amx-explore`。
