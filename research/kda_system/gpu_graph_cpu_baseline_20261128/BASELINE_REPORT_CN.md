# GPU 数据流 CPU baseline：28 November 2026

## 结论与比较边界

已经建立一个与 SGLang v0.5.23 Triton/FLA **KDA core 数据流**一致的 CPU baseline。GPU 参考 commit 为 `297e54fd105e974cdf401e5b4d20253a22c16f90`；CPU core 使用冻结的 `kda_gpu_port_v5::core`，SHA256 `ebf196a798a209f595c90fcf8fb9bfa380408c1e8d407ea3eb71f19be574af67`。统一 C++ operator 在 input projection 之后、output projection 之前执行短卷积、gate/β、该 core、gated RMSNorm。Python 每层只调用一次。baseline 的 C++ 源码中不存在 `kda_cache` 或 `kda_gpu_tuned_pad` 调用，运行时也不加载它们。

core 固定 C64、16-token 子块、原始 `NT*H<=256` 分支，保留 Q/K 独立归一化、FP32 gate prefix、完整 inverse、BF16 inverse/U/Z/weighted-key、Delta 和 incoming-state snapshot。state update 的 BV32 工作网格与 readout 的 BV64 工作网格分开。decode 使用冻结 port 的单 token BV32 recurrence。stock AVX-512、ATen reduction 与 oneDNN/AMX BF16 dot 是 CPU 必需的执行适配。

**边界说明：** 这是 GPU *数据流*移植，不是逐指令或逐 launch 模拟。GPU prefill 的 gate 激活与 chunk cumsum 融在一个 Triton kernel；当前 CPU 外层先做 gate/β 激活，port 再做 prefix。GPU gated RMSNorm 是一个 kernel；当前 CPU 外层用复用工作区上的 ATen 运算。GPU decode 短卷积在写出前融合 SiLU；当前 CPU decode 仍先生成 FP32 卷积结果再做 SiLU/BF16 转换。prefill 短卷积已经按 GPU 方式在卷积循环内完成 SiLU/BF16 写出。这些外层差异不属于 recurrence redesign；以后评估 core 收益时，baseline 和 candidate 必须共用同一外层实现。

## 验证结果

| 项目 | 结果 |
|---|---|
| Docker 构建 | 通过；容器镜像 `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503` |
| 合成 staged 对照 | 8 组 prefill/decode，包括 A3B B1/B4、prefix、safe gate、W3/W4；输出、卷积状态、KDA 状态全部逐位一致 |
| 冻结 core 的独立审计 | 27 组 independent core、34 组 stock primitive、20 组 adapter、22 组 SGLang frontend 检查通过 |
| Kimi-K3 真实权重 layer0 | 1,024-token prefill；相对独立层级参考，输出 normalized RMS `0.00511`，KDA 状态 `0.00191` |
| A3B 真实服务 | 1,286-token prefill + 1-token decode forward；20 个 KDA 层各调用一次 baseline operator；生成 token `[1008, 11751]`，首 token 与此前 optimized 路径相同 |
| 服务退出 | Docker 内 30000 端口连接拒绝；测试服务已停止 |

这轮是**实现与正确性验收**，没有运行配对、无插桩 A/A 性能 campaign。按七指标顺序，prefill-kernel、prefill-KDA-layer、e2e-prefill、decode-kernel、decode-KDA-layer、e2e-decode、e2e-total 的正式收益均为 **N/A**；合成验证脚本中的单次 phase 时钟不能当作收益。

## 凭据和接入

- C++ 单入口：`kda_gpu_graph_baseline.cpp`；源码 SHA256 `0a9fd981361857ae5959fc307f6744fd1d3cd8410d3c1b4ffd2ce9dd53bb22ef`，二进制 SHA256 `9d456b2f5c474d2cd87c98796571a0802717b8686dead5e57566bebc5ed96c30`。
- Mac 原始凭据：`evidence/build.json`、`evidence/validation.json`、`evidence/core_final_audit.json`、`evidence/k3_layer_smoke.json`、`evidence/a3b_smoke_20261128T094856Z/status.json` 和 `trace.jsonl`。
- AMX server 项目路径：`/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/research/kda_system/gpu_graph_cpu_baseline_20261128`。运行时设置 `PYTHONPATH=/workspace/research/kda_system/gpu_graph_cpu_baseline_20261128/plugin` 与 `AMX_KDA_GPU_GRAPH_BASELINE=1`。
- 当前 serving 适配仅支持普通 EXTEND 和每请求一个 token 的 DECODE、D128、SiLU、sigmoid output gate、有效且未打包的 cache slots。speculative verify、状态跟踪与物理 padding 明确拒绝。

前两次 A3B smoke 是脚本调试过程：首次把健康请求的 decode trace 也计入，第二次健康请求与目标请求并发导致 trace 归属断言失败。它们不用于上述结论；上述 A3B 结果只使用 `a3b_smoke_20261128T094856Z` 的隔离 trace。
