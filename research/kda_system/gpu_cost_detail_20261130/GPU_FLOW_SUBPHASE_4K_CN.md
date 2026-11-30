# A3B 4K：GPU-flow baseline 中四项“额外计算”的实测成本

## 正式七指标

本轮为单层 recurrent core 的 observer-only 子阶段诊断。prefill-kernel、prefill-KDA-layer、e2e-prefill、decode-kernel、decode-KDA-layer、e2e-decode、e2e-total 均为 **N/A**，不能把下列子阶段时钟填为正式收益。

## 范围与计时定义

当前 serving 路由的 V7 GPU-flow CPU baseline，B=1、T=4096、H=32、D=128、C=64，训练后 A3B layer0 数值 trace，零初始 FP32 state，64 个绑定物理核。在 `amx-a3b-bench` Docker 内执行（image ID `sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`，原版源码基线 `bc391c6704`）；原版 V7 与独立编译的细分插桩 V7 对同一输入交错采样。三个新进程、每进程 10 窗口，每窗口两个原版和两个插桩调用。普通版与插桩版的输出和最终 state 在零状态及非零续接状态均**逐位相同**。

下表“整阶段 wall”来自原版 V7 的阶段计时；“子阶段”来自插桩版该阶段**工作时间最长的 worker**。每项取 60 次调用的中位数。两类时钟边界不同，子阶段值不能与整阶段逐项相减。插桩版四个对应整阶段的中位数分别为 2.144、2.143、2.871、2.886 ms，接近原版的 2.157、2.162、2.804、2.826 ms。

| 用户关心的项目 | 原版所属整阶段 wall | 插桩子阶段关键 worker 耗时 | 具体边界 |
|---|---:|---:|---|
| **完整块逆** | “inter 系数 + 块逆” **2.157 ms** | **0.194 ms** | 16×16 对角逆、跨子块合并逆、存 BF16 inverse；其余主要是块间系数构造 **1.797 ms** |
| **U/Z 重算** | “operand + U/Z + Kend” **2.162 ms** | **U 0.321 + Z 0.257 = 0.578 ms** | 两个 GEMM、内部 BF16 pack 和 U/Z 写回；另有 operand 构造 **0.730 ms**、Kend **0.646 ms** |
| **state snapshot** | state 阶段 **2.804 ms**，readout 阶段 **2.826 ms** | **写 0.138 ms；后续读取并重排 0.363 ms** | 写入当前 chunk 的 BF16 旧 state；readout 再读它并重排。两处合计约 **0.501 ms**，分属两个阶段 |
| **独立 readout** | **2.826 ms** | 子阶段合计约 **2.735 ms** | 其中 Q×gate 操作数准备 **1.758 ms**，snapshot 读/重排 **0.363 ms**，两个 AMX GEMM **0.371+0.200 ms**，输出写回 **0.053 ms** |

“U/Z 重算”若指过去报告里笼统命名的**整个阶段**，应报 **2.162 ms**；若专指 U、Z 两个矩阵乘法和写回，是 **0.578 ms**。snapshot 的 0.363 ms 读取/重排已包含在 readout 的 2.826 ms 中，不能重复加总。

## 对原有解释的修正

1. **完整块逆不是 2.157 ms 的大头。** 直接插桩约 0.194 ms，块间系数构造约 1.797 ms。因此不能把整段“inter 系数 + 块逆”当成“省掉求逆”的收益。
2. **U/Z 的两个 GEMM 也不是整个 2.162 ms。** operand 准备和 Kend 各约 0.7 ms；它们是 GPU-flow 分阶段图中的额外物化/转换成本的重要组成，但重设计仍需完成等价的数学计算，不能把整阶段都算成可删除成本。
3. **snapshot 本身约半毫秒的写入加读取/重排**，另有 64 MiB BF16 snapshot 工作区。工作区在调用前复用，不是每次申请 64 MiB；这里没有实测 DRAM 字节数。
4. **独立 readout 占约 2.8 ms，但其中大部分并非“输出计算可以删除”。** 最大子项是每个 chunk/output tile 重建 Q×gate 操作数的约 1.76 ms；两次 GEMM 执行了必须有的读出数学。AMX graph 的收益更准确地描述为在 head-local state 流程中复用已有操作数并直接读出，减少独立全局阶段和重复转换，不能简单记作省掉 2.8 ms。

这些是**代码段占用时间**，并非去掉该代码段后的净延迟收益。求逆替换为前代求解、U/Z 替换为状态相关 residual、独立 readout 改为局部读出后，各项的计算/缓存/调度都会改变；净收益需要单因素 ablation。现有 A/A envelope 偏差中位数为原版 **7.7%**、插桩版 **8.6%**，最大为 **24.9%/26.8%**，各自仅 6/30 窗口满足项目 5% 门槛；精确毫秒数仅用于机制判断，尚不能作为论文正式收益。

## 复现

插桩库只增加细粒度计时，未改普通 V7：`kda_gpu_port_v7_detail.cpp`、`build_detail.py`、`profile_detail_4k.py`、`analyze_detail.py`、`run_host.sh`。原始三进程 JSON（gzip）在 [evidence](evidence)。trace SHA256 和两份二进制 SHA256 保存在 JSON 中；采样后 `amx-explore` 已恢复。
