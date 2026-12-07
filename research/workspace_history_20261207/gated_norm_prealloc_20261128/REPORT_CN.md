# Prefill gated RMSNorm 预分配实现与验证（2026-11-28）

## 改动

新版统一 C++ operator `kda_unified_cpu_v3` 在模型实际 forward 开始前调用 `reserve_norm_workspace(positions, tokens, local_heads)`。它按当前 prefill 形状预留并预触页，然后在该调用线程上保留高水位容量，供这一轮所有顺序执行的 KDA layers 和后续同线程请求复用。容量不足时才增长；prefill norm 阶段会检查容量，防止首次分配悄悄发生在层内。首次预留仍计入该次模型调用和请求的耗时。

原版 norm 每层物化 8 个完整大小的 FP32 张量；新版用两块完整 FP32 缓冲和一块 `[T,H,1]` 均值缓冲，在预留区域内完成转换、平方、均值、rsqrt、weight、sigmoid 和 gate 乘法。BF16 输出仍新建，保持下游张量所有权。decode 使用原有 norm 路径，本次没有 decode 性能采样。

工作区是调用线程私有的，避免不同 forward 线程共享可写临时数据；同一线程的各 KDA layers 复用同一容量。A3B 的 1286×32×128 需要 42,304,256 字节（约 40.3 MiB），K3 的 1024×96×128 需要 101,056,512 字节（约 96.4 MiB）。A3B 4096-token 首段需要约 128.5 MiB，而不是每层分别保留一份。容量保持到线程退出；如果服务线程迁移，新线程会单独预留。

## 正确性

- Docker 内 10 组 prefill 验证覆盖两种 KDA core、B1/B2/B4、prefix、W3 卷积、bias、A3B 实际头数。新版与原分阶段参考的输出、卷积状态和 KDA 状态均逐元素一致。
- K3 训练权重与真实 layer0 1024-token 输入：v3 对 v2 的 operator 输出、卷积状态和 KDA 状态均逐元素一致。完整 layer 对独立 oracle 的 normalized RMS error 为 0.00379，与前一版相同。
- A3B SGLang 实际服务：v2/v3 六轮生成 token 的 SHA256 完全相同。正式采样各 6 条，均为 1286-token `EXTEND`；decode 未插桩。

## Prefill 耗时诊断

下面是两个独立会话的中位数，**用于核对局部改动，不作为正式收益结论**。宿主 CPU 未独占，尤其是输入投影在两次会话间有明显波动。每种服务会话预热两次、采样六次，K3 完整层预热两次、采样五次。

| 真实层 | 旧 v2 norm | 新 v3 norm | 旧 v2 operator | 新 v3 operator | 旧 v2 整层 | 新 v3 整层 |
|---|---:|---:|---:|---:|---:|---:|
| A3B layer1，1286 token | 19.01 ms | **0.99 ms** | 48.21 ms | 26.14 ms | 103.19 ms | 59.41 ms |
| K3 layer0，1024 token | 64.10 ms | **5.05 ms** | 133.62 ms | 82.73 ms | 652.21 ms | 649.39 ms |

A3B 输入投影的两次中位数分别为 27.95 和 4.47 ms；K3 分别为 64.09 和 120.85 ms。因此整层和端到端差值不能全部归因于 norm。更直接的证据是 C++ operator 内的 norm 阶段、位级输出检查及工作区复用记录。K3 单独 operator 的 norm 从 60.62 ms 到 4.54 ms；recurrence 分别为 4.55 和 3.90 ms，表明这次更改主要作用于 norm。

A3B 预留记录显示：首次 1286-token warmup 扩容和预触页耗时 **7.87 ms**；后续正式请求的预留检查中位数 **0.021 ms**。这项一次性成本在模型 forward 入口发生，不在 layer 的 norm 阶段。K3 1024-token 首次预留约 **10.11 ms**。

## 使用与证据边界

- 正常 SGLang 服务设置 `PYTHONPATH=/workspace/research/kda_system/gated_norm_prealloc_20261128`、`AMX_KDA_UNIFIED_PLUGIN=1`、`AMX_UNIFIED_CORE=optimized` 即加载 v3；A3B 诊断服务使用同一运行时加选中层插桩。直接调用 v3 prefill operator 时，需在同一调用线程先运行 `reserve_norm_workspace`。
- 当前 v3 是可运行、已验证的后续实验基线；旧 v2 源码与二进制保留，用于对照和复现先前结果。未把表中跨会话整层差值写成七项正式收益；e2e-prefill、decode 和 e2e-total 本轮没有成对实验数据。
- v3 源 SHA256：`735ab8eb435ca9aa971e66eb1bbe2e9105753cd54931d7b0bf1d1d5d4bac6f5d`；二进制 SHA256：`9e1f1803792e72399595252dec1c186f9e3d3945793b4231719bb970e797b3e5`；Docker 镜像 digest：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`。
- 工作区的高水位按线程保留，增加常驻内存。现有服务与 K3 layer 测试都是同步的、层间顺序执行；若以后引入同一线程上可重入的异步层执行，应重新检查工作区所有权。

## 文件

- [最新 prefill layer latency breakdown](./layer_breakdown_v3/REPORT_CN.md)
- [v3 C++ operator](./kda_unified_v3.cpp)、[SGLang 运行时](./unified_runtime_v3.py)、[普通服务入口](./sitecustomize.py)
- [编译收据](./build_receipt.json)、[10 组 prefill 正确性](./validation_v3.json)、[K3 真实层结果](./k3_layer_v3.json)
- [A3B 实际服务 prefill trace](./a3b_prefill_layer/layer_trace.jsonl) 和 [状态](./a3b_prefill_layer/status.json)
