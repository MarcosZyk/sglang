# A3B INT8 在 AMX CPU 上的 routed MoE 实验（2026-11-29）

## 结论

这台 Xeon 6982P-C 有 `amx_int8`。对官方 Kimi-Linear-48B-A3B-Instruct 的 layer 1 专家权重做**按输出通道对称 INT8 量化**，激活在 SGLang CPU MoE 内动态量化，实际调用 `fused_experts_cpu(INT8_W8A8)`。在同一服务进程、同一 1024-token 输入中，仅将 layer 1 的 routed MoE 从 BF16 切到该 AMX W8A8 路径：

- routed MoE 的 A1/B/A2 配对中位收益 **1.99 ms，1.11×**；
- 完整 KDA layer 的配对中位收益 **1.71 ms，1.06×**；
- KDA C++ operator 没有可分辨的变化；完整模型的 INT8 端到端收益尚未测量。

收益真实但不大。W8A8 确实利用了当前 CPU 的 AMX INT8 路径，也避开 Ling FP8 路径在 forward 中将权重解包到 BF16 tile 的方式；但 A3B 与 Ling 的模型形状不同，不能用两者绝对耗时推算跨模型收益。INT8 专家权重存储量为 BF16 的一半，这不意味着整个 MoE 的 forward 时间减半：路由、激活动态量化、两次 GEMM、临时缓冲和归并仍在执行。当前结果只测了一层的 routed experts，**不能推断所有层 INT8 化后的端到端收益或文本质量**。

## 公开 8-bit checkpoint 与 AMX kernel 的匹配

核对了公开的 [cyankiwi/Kimi-Linear-48B-A3B-Instruct-AWQ-8bit](https://huggingface.co/cyankiwi/Kimi-Linear-48B-A3B-Instruct-AWQ-8bit) 配置，revision `e78440cf9bd8791e7d969e96b49c1f17b21c2365`（经 `hf-mirror.com` 读取元数据）。它是 `compressed-tensors` 的 `pack-quantized`、**group size 32 的 W8A16 weight-only AWQ**：`input_activations=null`。该 checkpoint 的专家权重格式不能直接走当前 SGLang CPU 的 AMX `INT8_W8A8` MoE kernel；通用 WNA16 MoE 选择的是 GPU Marlin 路径，而 Intel AWQ MoE 后端实现的是 INT4_W4A8。因而完整约 54 GB 的 AWQ 权重**没有下载**，避免将不兼容格式的加载失败误记为 AMX INT8 性能。

用于本实验的 INT8 权重由服务器上已下载的**官方 BF16 A3B checkpoint** 生成，而不是把 AWQ8 再量化一次。layer 1 的 `w1/w3/w2` 先按输出通道使用 `max(abs(weight))/127` 量化为 signed INT8，再按 SGLang CPU 的 VNNI 布局预打包；准备工作不在 forward 计时内。BF16 与 INT8 都用同一官方权重、同一输入与 routing。

## 七组指标

模型 revision `e1df551a447157d4658b573f9a695d57658590e9`，SGLang 0.5.22、PyTorch 2.14.0+cpu，Docker image digest `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`，64 CPU cores。服务关闭 radix cache，目标是 A3B KDA layer 1、1024-token prefill、只生成 1 token。A1/B/A2 在同一进程内每轮顺序执行，2 轮预热、4 轮正式配对。每轮基线取 `(A1+A2)/2`，下列收益为 4 轮的**配对中位数**。A1、B、A2 列为各自 4 次的中位耗时，不能直接用三列中位数相减代替配对收益。

| 指标 | BF16 A1 | layer-1 MoE INT8 B | BF16 A2 | 配对结果 |
| --- | ---: | ---: | ---: | --- |
| prefill-kernel | 5.11 ms | 5.29 ms | 5.17 ms | 无可分辨变化；中位 A/A 漂移 0.11 ms |
| prefill-KDA-layer | 30.36 ms | 28.63 ms | 30.61 ms | **快 1.71 ms，1.06×**；4/4 轮收益为正 |
| e2e-prefill | N/A | N/A | N/A | 单层 INT8，未建立完整模型的严格 prefill 配对时钟 |
| decode-kernel | N/A | N/A | N/A | 未采样 |
| decode-KDA-layer | N/A | N/A | N/A | 未采样 |
| e2e-decode | N/A | N/A | N/A | 未采样 |
| e2e-total | N/A | N/A | N/A | 未采样 |

`prefill-kernel` 的边界是输入投影后、输出投影前的完整 KDA C++ operator；`prefill-KDA-layer` 是含投影与 MoE 的完整 selected decoder layer。B 只替换 routed MoE。KDA operator 的配对中位差为 0.076 ms，小于 A/A 漂移，不能解释为 INT8 对 KDA core 的收益。完整层的 4 轮配对收益分别为 **0.99、2.33、2.24、1.18 ms**。请求级耗时含服务边界及生成 1 token，波动显著，未冒充 `e2e-prefill`。

### MoE 内部

| 阶段 | BF16 A1 | INT8 B | BF16 A2 | 配对中位收益 |
| --- | ---: | ---: | ---: | ---: |
| routed experts | 20.10 ms | 18.05 ms | 20.20 ms | **1.99 ms，1.11×** |
| 整个 MoE | 21.18 ms | 19.23 ms | 21.27 ms | **1.91 ms，1.10×** |

4 轮 routed experts 的配对收益分别为 **1.73、2.34、2.25、1.72 ms**；A/A 中位漂移约 0.14 ms。服务的 12 次正式请求输出 token ID 均为 `11`，A1、B、A2 一致。这只是单 token smoke check，不证明完整 INT8 模型的文本质量。

## 独立 MoE 对照和数值检查

另在同一 Docker 中直接调用原版 `sgl_kernel.fused_experts_cpu`：使用官方 layer 1 的 **256 个真实专家权重**，以及从真实 SGLang prefill 抓取的 1024 个 MoE 输入、top-k ID 和 router weight。该请求触及 207 个专家；同一 routing 用于 BF16 与 INT8。3 次预热、12 次正式调用，并加入第二组 BF16 A/A：

| 路径 | 中位时间 |
| --- | ---: |
| BF16 | 19.625 ms |
| AMX INT8 W8A8 | 17.372 ms |
| BF16 A/A | 19.598 ms |

12 轮 `BF16-INT8` 差值全为正，配对中位 **2.342 ms**；两路径中位时间比 **1.13×**。INT8 与 BF16 的 MoE 输出相对 RMS 差约 **3.07%**，平均绝对差 **0.000133**，最大绝对差 **0.00330**，输出均为有限值。这是单层 MoE 数值差，不是语言质量评估。专家权重本体由 BF16 **3.375 GiB** 降至 INT8 **1.688 GiB**，另有少量 FP32 scale。生成 INT8 权重和 VNNI 预打包均发生在测量前。

作为 routing 敏感性诊断，使用同一真实权重但合成 BF16 激活和均衡路由（每个专家 32 个 token）的另一组中位数为 BF16 **25.52 ms**、INT8 **23.21 ms**、BF16 A/A **24.85 ms**。这一组是合成 workload，不作为真实请求收益。

## 复现与原始数据

- [真实 serving 输入的独立 MoE 对照](results/a3b_real_experts_real_input1024.json)、[均衡路由诊断](results/a3b_real_experts_balanced1024.json)、[捕获的 MoE 输入与 routing](results/actual_moe_input_1024.pt)。
- [单层 A/B/A 汇总与逐轮配对](results/a3b_layer_ab_summary.json)、[完整服务 status](evidence/layer_ab_status.json)、[逐请求单层 trace](evidence/layer_ab_trace.jsonl)、[捕获服务 status](evidence/capture_status.json)。
- [权重量化与直接 MoE 对照脚本](benchmark_moe_w8a8.py)、[捕获脚本](capture_real_moe.py)、[INT8 A/B 服务脚本](run_layer_int8_ab.py)、[INT8 MoE 替换插件](plugin_int8/profile_runtime.py)、[汇总脚本](analyze_layer_ab.py)。
- INT8 layer 1 预打包权重仅保存在 AMX server 的 `/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/research/kda_system/a3b_int8_20261129/results/a3b_layer1_w8a8_packed.pt`（约 1.7 GiB，SHA256 `985cc311b26d3fdc0423ba606bef1c8e0517031e01b2e42542250280eeb085ae`），未拉到 Mac。相关源码 SHA256 和启动参数记录在服务 status 中。
