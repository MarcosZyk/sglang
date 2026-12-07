# A3B 与 K3 单层 KDA prefill latency breakdown（2026-11-28）

**采样口径：** AMX server 上同一 Docker 镜像、SGLang 0.5.22、CPU 64 核绑定，batch 1、1024 输入 token、1 输出 token。每个模型各自启动一次，2 次预热、6 次测量；下表为六次的独立中位数。A3B 是完整预训练模型的真实 SGLang serving，选 decoder layer1（KDA + MoE）；K3 是 SGLang 原生 `KimiK3DecoderLayer` 的 layer0（KDA + dense SiTU MLP），使用真实 layer0 权重，embedding / LM head 为 dummy。两者串行运行，数值用于各自 breakdown，**不是跨模型加速比**。共享服务器没有独占 CPU；这是插桩诊断，不是多进程 A/A 性能收益结论。

复现版本：镜像 `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；A3B 模型 revision `e1df551a447157d4658b573f9a695d57658590e9`，K3 模型 revision `f831ab66814297da540d832a5235f8e904f29d06`。K3 profile 插桩源码 SHA256 为 `d24fa182f39405c032d87f086718076a6757d6054b12979dc3489444b8ea1ce9`，A3B runner 为 `f3da3d2ca660344fadafc622f1c778a9b31e53f5ef42f85711db5f0572fc5bfa`；完整启动参数及校验见原始 status。

按项目七指标口径，`prefill-kernel` 指 **recurrence core**，`prefill-KDA-layer` 指含 FFN 的完整 decoder layer。其余五项未做相应实验。

| 指标 | A3B layer1 | K3 layer0 |
| --- | ---: | ---: |
| prefill-kernel（recurrence core） | **3.80 ms** | **87.39 ms** |
| prefill-KDA-layer（完整层） | **32.00 ms** | **1033.85 ms** |
| e2e-prefill | N/A | N/A |
| decode-kernel | N/A | N/A |
| decode-KDA-layer | N/A | N/A |
| e2e-decode | N/A | N/A |
| e2e-total | N/A | N/A |

## 完整层的顶层阶段

括号中为该阶段中位数除以整层中位数。各阶段分别取中位数，所以列内数值不要求严格相加。

| 阶段 | A3B layer1 | K3 layer0 |
| --- | ---: | ---: |
| Attention prepare：residual / input norm | 0.08 ms (0.2%) | 15.00 ms (1.5%) |
| Attention：输入投影、KDA operator、输出投影 | 9.60 ms (30.0%) | 419.94 ms (40.6%) |
| Attention finish | 0.03 ms | 0.05 ms |
| FFN prepare：residual / post-attention norm | 0.09 ms (0.3%) | 112.93 ms (10.9%) |
| FFN：A3B MoE；K3 dense SiTU MLP | 21.88 ms (68.4%) | 496.44 ms (48.0%) |
| FFN finish | 0.06 ms | 0.09 ms |
| **完整 decoder layer** | **32.00 ms** | **1033.85 ms** |

K3 的 attention prepare 中，input RMSNorm 为 **6.58 ms**；FFN prepare 中，post-attention RMSNorm 为 **8.38 ms**，其余约 **106.28 ms** 主要是 K3 attention residual bank 的聚合及 boundary 操作。这个“其余”是相减所得，包含少量调度和张量操作，不能全部算作 bank kernel。

## Attention 内部

| 阶段 | A3B layer1 | K3 layer0 |
| --- | ---: | ---: |
| 输入投影 | 2.92 ms | 136.93 ms |
| KDA C++ operator，含短卷积、门控、recurrence、gated RMSNorm | 5.62 ms | 258.66 ms |
| 输出投影 | 0.84 ms | 19.94 ms |
| 投影间的 metadata / 其他 | A3B metadata 0.11 ms | K3 attention 其他约 7.06 ms |

KDA C++ operator 内部的 phase clock：

| phase | A3B layer1 | K3 layer0 |
| --- | ---: | ---: |
| prepare | 0.012 ms | 0.024 ms |
| short convolution | 0.88 ms | 16.88 ms |
| gate / beta | 0.34 ms | 48.87 ms |
| **recurrence core** | **3.80 ms** | **87.39 ms** |
| gated RMSNorm | 0.42 ms | 92.98 ms |
| operator wall 与 phase clock 之差 | 约 0.035 ms | 约 6.48 ms |

K3 的 KDA operator 占整层约 **25.0%**，其中 recurrence core 占整层约 **8.5%**。A3B 的对应比例约为 **17.6%** 和 **11.9%**。K3 有 96 个 head、7168 hidden size；A3B 为 32 个 head、2304 hidden size，故这些绝对毫秒不能直接解释成哪个实现更优。

## FFN 内部

| A3B MoE | 延迟 | K3 dense MLP | 延迟 |
| --- | ---: | --- | ---: |
| routed experts | 20.75 ms | SiTU activation | 350.70 ms |
| shared experts | 0.72 ms | merged gate/up AMX 投影 | 80.30 ms |
| router projection | 0.09 ms | down AMX 投影 | 48.58 ms |
| routing top-k | 0.12 ms | 其他 | 约 15.35 ms |
| **MoE 合计** | **21.88 ms** | **MLP 合计** | **496.44 ms** |

K3 的 SiTU activation 单项约占整层 **33.9%**。它在当前 SGLang CPU 路径中使用逐元素 PyTorch FP32 运算；gate/up 与 down 均命中 SGLang packed BF16 AMX linear。A3B 的 routed experts 命中 `UnquantizedFusedMoEMethod.forward_cpu` 的 AMX `fused_experts_cpu` 路径。

## 验证与边界

- A3B 六次测量均为一次 1024-token EXTEND，选中层各调用一次 KDA operator 和一次 CPU MoE；输出 ID 一致。整层六次范围 **31.07–48.16 ms**。
- K3 六次测量均为真实权重的 1024-token SGLang layer0 EXTEND；输出 ID 一致，qkvg / output / gate-up / down 投影 AMX 分派均为真。整层六次范围 **1016.73–1070.35 ms**。
- K3 residual bank 使用 SGLang 自带的 eager Torch CPU reference，因为该版本的原生快速路径是 Triton GPU kernel。此处为正确 CPU 适配，仍可能是后续系统性能瓶颈。
- K3 之前的手写 `profile_k3_prefill_layer.py` 不走 SGLang serving，且返回完成相加后的 attention + MLP；本报告的 K3 数值来自原生 SGLang layer boundary。K3 当前 layer 返回 MLP contribution，attention residual 由 residual stream 传给后续计算。
- 本次只采样 prefill。完整 K3 e2e、decode 和七指标收益比较仍为 N/A。

原始数据：[A3B status](gpu_graph_cpu_baseline_20261128/evidence/a3b_prefill_layer_profile_20261128T111619Z/status.json)、[A3B layer trace](gpu_graph_cpu_baseline_20261128/evidence/a3b_prefill_layer_profile_20261128T111619Z/layer_trace.jsonl)、[K3 status](k3_sglang_layer_20261128/evidence/prefill_profile_1024_20261128/status.json)、[K3 layer trace](k3_sglang_layer_20261128/evidence/prefill_profile_1024_20261128/layer_trace.jsonl)。
