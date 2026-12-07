# GPU-flow CPU baseline V6：A3B 8K prefill breakdown

## 实现结论

以固定的 SGLang v0.5.23 GPU KDA 数据流为参照，V6 修正了以下 baseline 工程问题：

1. prefill gate/β 只保留一份供 core 直接消费的 FP32 chunk prefix；删除未起作用的 `owned` 判断。prefix 在统一 operator 内是 token-major `[T,H,D]`，core 使用显式 stride 读取，不再误按 chunk-major 解释。CPU 上激活和 scan 仍是两个循环，未声称逐指令复刻 GPU 的单 Triton kernel。
2. 对角系数按 GPU 的分支组织：普通 gate 大 grid 用逐 token FP32 归约；small grid 用 16×16 FP32 GEMM；safe gate 大 grid 在对角阶段预求子块 inverse。FP32 GEMM 使用 stock CPUBlas，是 GPU FP32 `tl.dot` 的 CPU 库映射。
3. inter 对角块的 QK、KK 两个 dot 共用加权 K 的一次 BF16 转换与 pack。
4. small-grid U/Z（GPU W/U）复用一次 BF16 inverse 转换，不再分配该分支用不到的全局 inverse。CPU 库仍用完整 C64 GEMM；改成多个三角子块调用是否获益没有实测，因此此处只做到公式与分支对齐。
5. serving adapter 只加载 V6 核心和统一 operator；去掉不可达的 shadow 分支及无效配置路径。A3B 实测还启用此前验证过的 MoE 预留工作区和 activation pool。它们是基础工程，不计为 KDA/AMX redesign 收益。

冻结 V5 的源码、二进制和已有结果未作为本轮数字的对照。V6 的 [core](kda_gpu_port_v6.cpp)、[统一 operator](kda_gpu_graph_baseline_v6.cpp)、[serving adapter](unified_runtime_v6.py) 和 [构建收据](build_receipt.json) 记录了当前实现。

## 8K 实验口径

- A3B：`Kimi-Linear-48B-A3B-Instruct`，真实 SGLang CPU serving 的 KDA decoder layer 1，H32/D128，普通 gate。输入 8192 个 token ID：取现有 6843-token 记录，重复其非 BOS 部分至 8192。仅输出 1 token。
- 服务维持 `chunked-prefill-size=4096` 和 `max-prefill-tokens=4096`；每个请求实际是两次连续 `EXTEND`，分别处理 4096 token，第二次的 prefix length 为 4096。两次均走 C64 的普通 gate 大 grid。下表的层与 core 数字是**每个 8K 请求中两次选定层调用的配对合计**。
- 64 个绑定 CPU core，Docker image `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`，模型 revision `e1df551a447157d4658b573f9a695d57658590e9`。2 次 warmup、6 次正式请求；每请求选定层执行两次，每次恰好一次统一 operator、一次 AMX MoE。正式窗口 activation pool 均为 0 miss，MoE 每次走预留工作区候选路径。6 次输出均为 token ID **288**，与独立未启用工作区的 V6 对照一致。
- 毫秒数先在每个请求中合并两次选定层，再对 6 个请求取中位数。占比先逐请求计算，再取中位数。各行的中位数不能直接相加。进程内插桩数据用于定位实现成本；没有在这里计算 V5/V6 或 AMX redesign 的加速比。

### 七指标

| 指标 | V6 baseline 绝对耗时 |
|---|---:|
| prefill-kernel（完整 GPU-flow recurrent core，两次） | **27.25 ms** |
| prefill-KDA-layer（完整 decoder layer 1，两次） | **102.41 ms** |
| e2e-prefill | N/A：没有单独记录首 token 到达时间 |
| decode-kernel | N/A：正式窗口无 decode forward |
| decode-KDA-layer | N/A |
| e2e-decode | N/A |
| e2e-total | **2857.62 ms**：带插桩的 8K 输入、1-token 输出请求完成时间 |

e2e-total 的 6 次范围为 **2841.92–2966.29 ms**；它包含整模型、SGLang 调度、HTTP 和插桩开销，不能用单层时间相加推算。

### 完整 KDA decoder layer 1

| 阶段 | 8K 两次合计中位数 | 占完整层 |
|---|---:|---:|
| **完整层** | **102.41 ms** | **100%** |
| KDA attention | 57.74 ms | 56.53% |
| ↳ 输入投影 | 14.28 ms | 13.95% |
| ↳ 序列元数据 | 0.34 ms | 0.33% |
| ↳ **统一 KDA operator** | **37.53 ms** | **36.89%** |
| 　 ↳ 短卷积 + SiLU/BF16 写出 | 5.27 ms | 5.12% |
| 　 ↳ gate / β / chunk prefix | 2.03 ms | 1.94% |
| 　 ↳ **recurrent core** | **27.25 ms** | **26.80%** |
| 　 ↳ gated RMSNorm | 2.90 ms | 2.77% |
| ↳ 输出投影 | 5.13 ms | 4.88% |
| **MoE / FFN** | **43.43 ms** | **42.52%** |
| ↳ routed experts | 37.23 ms | 36.54% |
| ↳ shared experts | 4.51 ms | 4.37% |
| attention / FFN 边界与其余层逻辑 | 约 0.91 ms | 约 0.9% |

两次 4K 调用的完整层中位数分别为 **51.07 / 51.17 ms**；recurrent core 分别为 **13.69 / 13.55 ms**。延续状态没有产生明显的第二段额外时延。

### recurrent core 内部

| 阶段 | 8K 两次合计中位数 | 占 core |
|---|---:|---:|
| Q normalization | 0.74 ms | 2.58% |
| K normalization | 0.89 ms | 3.22% |
| 对角系数 | 4.12 ms | 15.08% |
| inter 系数 + full inverse | 4.12 ms | 15.01% |
| U/Z/Kend recompute | 5.00 ms | 18.22% |
| state update | 6.52 ms | 23.68% |
| independent readout | 5.19 ms | 19.25% |
| core 入口、缓冲准备及计时边界差 | 约 0.76 ms | 约 2.8% |

chunk prefix 已在统一 operator 的 gate/β 阶段生成，core 内该项接近零；不能重复计入。最后一行是时钟边界差，不能未经采样归因为拷贝。

## 正确性与复现

[统一 operator 验证](evidence/validation.json) 覆盖 9 个用例：普通/safe gate、small/large grid、ragged、多序列、前缀延续、strided QKV、decode。相对冻结 V5，输出几乎全部逐位一致；safe large 的输出 normalized RMS difference 为 `5.21e-6`，状态逐位一致。[独立 FP64 递推验证](evidence/core_validation.json) 覆盖 5 个 prepared-prefix core 分支，输出最大 normalized RMS error 为 **0.00420**，状态最大为 **0.00154**，均在 BF16 baseline 的既定 `0.02` 门槛内。真实 serving 的原始 [状态和构建哈希](evidence/a3b_8k_prefill_layer_profile_20261130T020529Z/status.json)、[逐层 trace](evidence/a3b_8k_prefill_layer_profile_20261130T020529Z/layer_trace.jsonl) 及 [逐请求汇总](evidence/a3b_8k_prefill_layer_profile_20261130T020529Z/summary.json) 均保留。

在 AMX server 的 `amx-a3b-bench` Docker 中运行 [build_v6.py](build_v6.py)、[validate_v6.py](validate_v6.py)、[validate_core_v6.py](validate_core_v6.py)、[profile_a3b_8k.py](profile_a3b_8k.py)。profiling runner 会占用共享 pipeline lock；执行时需暂停 `amx-explore`，结束后恢复。
