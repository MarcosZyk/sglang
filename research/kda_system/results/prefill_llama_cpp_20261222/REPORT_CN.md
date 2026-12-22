# 固定64核：llama.cpp CPU KDA prefill 外部 baseline

已完成 B1/H32/D128、1K/2K/4K/8K/16K/32K 的 kernel 层对比。V 相对未修改的 llama.cpp/GGML CPU 实现的直接配对收益为 **8.59–11.13倍**。全部构建、功能检查、采样和导出在 Docker 内执行，保留全部90个时钟和36个直接对照，没有删除样本或自动性能重跑。

## 结果

单位 ms。G、L 延迟为3组配对两端均值的中位数，V 为3次共享候选调用的中位数；收益独立取直接配对比值中位数，不是把这些绝对中位数相除。

| tokens | G | llama.cpp (L) | V | G/V 配对收益 | L/V 配对收益 |
|---|---:|---:|---:|---:|---:|
| 1K | 3.027 | 10.801 | 1.261 | 2.490 | 8.593 |
| 2K | 5.917 | 21.445 | 2.342 | 2.554 | 9.159 |
| 4K | 11.759 | 42.849 | 4.212 | 2.792 | 9.934 |
| 8K | 22.789 | 88.823 | 8.076 | 2.820 | 10.999 |
| 16K | 46.936 | 187.786 | 16.878 | 2.800 | 11.126 |
| 32K | 94.186 | 363.179 | 34.996 | 2.684 | 10.356 |

[主表 CSV](main.csv) / [JSON](main.json)。[summary.json](summary.json) 另保留每长度 L/V 收益中位数对应的同一轮 G/L/V 实际时钟，三列在该文件内严格共享一个 round；其 G/V 是该轮比值，不能冒充 G/V 全部配对的中位数。全部18轮及90个原始时钟在 [pairs.json](pairs.json) / [samples.jsonl](samples.jsonl)。

这组使用现有六组真实 KDA 层输入的**冻结输入回放**，三条路径在同一进程内消费相同数据。公共输入/状态恢复会影响缓存和线程前序，因此不能把本组 llama.cpp 延迟与之前真实 serving paper 主表的 V 延迟相除。G/V 已在本组直接重采；本结果只覆盖 kernel，不代表 layer/model/E2E。

## 外部实现与计时范围

上游为 [llama.cpp b13598/a1798caa4710](https://github.com/ggml-org/llama.cpp/commit/a1798caa4710c4e0a59bdad63f2e8aae69e1b65f)，没有修改上游 KDA 源码或算法。G/V 使用原先验证的 .so，未重建和修改其数学实现。

L 调用上游 GGML 的 RMSNorm+scale 和 GATED_DELTA_NET。其 CPU 实现按 sequence*head 分任务、head 内逐 token 递推，采用 FP32 SIMD，未使用 AMX chunk GEMM，也没有 V 的 head 内两个 value 切片。B1/H32 下 recurrence 的独立任务只有32个；Q/K normalization、转换和拷贝阶段可使用全部64个 worker。这与我们的 N 的 head 调度相近，但 N 保留了 chunk 矩阵计算，不能把 L 视为 N 的同一实现。

输入均为原始 BF16 QKV、FP32 activated gate/beta/state，输出为 BF16。L 在上游图内把 BF16 输入转为 FP32、按模型原有方式 normalize Q/K，递推保持其原有 FP32 数学；G/V 保留其原有 AMX/BF16中间量，因此跨算法采用 NRMS 验收，不宣称逐位一致。

C++ body 时钟：
- G/V：原 run_out 的参数检查、共同 output zeroing、prepare/consume、派发及结束同步。
- L：参数检查、相同 output zeroing、BF16->FP32 输入转换、Q/K normalization、上游递推、BF16 output 和最终 state 写回、GGML graph 派发/同步。
- 公共 conv、gate/beta 激活、G chunk64 prefix、固定输入 buffer 刷新与初始 state 恢复在时钟外。
- L 的图、backend buffer、threadpool、cplan 和 scratch 在时钟前建立并充分预热；不用逐调用申请 workspace 的 convenience API。

这组是加入独立实现的端到端 recurrence-core 对照，尚未单独拆分 L 的 normalization/转换/派发/递推时钟；不能把全部差距定量归因为某一个阶段。

## 隔离、数值与异常点

使用 cpu_plan 的 P64/interleaved：后两个物理组各32个计算核，预留对应全部 SMT 兄弟，helper/client 使用支持核，宿主其他进程由原 isolation helper 移开。上游 GGML 编译 GGML_OPENMP=ON，与 G/V 共用 iomp。除了逐路径64个 worker的单核 affinity 记录，还验证了 GGML 的实际版本化 GOMP_parallel relocation 指向 /opt/.venv/lib/libiomp5.so，避免仅根据库加载列表认定线程资源相同。

- T65/nonzero state 的独立 FP32 token recurrence：L output NRMS=7.08e-6，final state NRMS=1.69e-7，均通过1e-4阈值。
- 六个完整负载 L/G：output NRMS最大0.002813、final state NRMS最大0.001008，均通过预先规定0.02。
- V/G 全部通过；各自正式输出/state 与各自预热结果逐位一致。
- 正式计时区间 growth/reservation 增量为0。
- 所有路径的64 worker实际 affinity通过，环境恢复 errors=[]、affinity_mismatches=[]。

1K 的 G 有明显异常时钟：G 两端均值范围2.967–5.165ms，最大 A/A=71.33%，其余两轮也为21.29%和16.52%。本轮没有分解该尖峰的因果机制；该 G 点仅保留为探索记录，不作为稳定的论文定量点。L 的1K最大 A/A=5.05%，六长度最大5.32%；2K–32K的G最大 A/A=5.42%。所有原始样本保留，未因异常追加整轮性能测试。

首次 run0 在功能阶段因外部 GGML tensor view缺少backend buffer关联而失败，没有产生性能样本，随后修复适配器并确认环境恢复。run1 完成全部配置；失败的日志和恢复回执也进入原始归档。

[功能检查](functional.json)、[worker audit](worker_audits.json)、[OpenMP实际解析](openmp_resolution.json)、[恢复回执](isolation_restored.json)、[总验收](verification.json)、[源码/二进制/输入版本](provenance.json)。

## 复现与归档

代码：[上游适配器](../../native/llama_cpp.cpp)、[Docker构建](../../native/build_llama_cpp.py)、[采样脚本](../../bench/compare_llama_prefill.py)、[配置](config.json)、[最小实施计划](PLAN_CN.md)。

从固定上游 commit 用 git archive导出 ggml/ 子目录到 ignored build/external/llama_ggml_source.tar，并解压到 build/external/llama.cpp；在 Docker 中用 uv 安装 cmake==3.25.0 到 build/external/deps。Docker 执行 native/build_llama_cpp.py，然后在宿主用 bench/run_isolated.sh，参数为本 config、全新 out、64、1200、llama_prefill、interleaved。

主表也可在 Docker 中用 compare_llama_prefill.py 的 --export-only 从 pairs.json 重新导出；该导出不启动线程/模型或性能采样。采样结束后脚本仅增加了这个离线导出入口，实际测量时的脚本及其 SHA 保存在 raw_context.tar.gz，计时路径未改变。

[raw_context.tar.gz](raw_context.tar.gz) 保留两次执行的全部运行目录、日志、隔离与恢复、测量源码和构建回执；SHA见 [raw_manifest.json](raw_manifest.json)。构建产物和外部源码均在 ignored build/，没有覆盖既有 G/V 库或增加旧实现副本。
