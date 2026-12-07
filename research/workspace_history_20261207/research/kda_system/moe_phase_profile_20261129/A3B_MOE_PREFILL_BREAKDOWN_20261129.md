# A3B layer1 MoE prefill latency breakdown（2026-11-29）

## 口径

真实完整模型 SGLang serving 中的 KDA decoder layer1；batch 1、1024 输入 token、1 输出 token、64 个不同物理核；2 次预热、6 次测量。表中均为六次**独立中位数**，同列相加可能与总数略有差异。共享机器没有 CPU 隔离。这是阶段插桩诊断，没有原实现与候选实现的配对 A/B，**不是加速比**，也没有新 decode 数据。

MoE 本身仍走 A3B 的 `KimiMoE.forward`：shared expert → router → top-k → routed `UnquantizedFusedMoEMethod.forward_cpu` → shared/routed 合并。routed CPU op 使用从当前 SGLang 0.5.22 `moe.cpp` 复制并只加时钟的隔离编译版，不替换安装的 `sgl_kernel` 二进制；BF16 小样例对原 op 输出**逐位一致**。真实 serving 六次输出 ID 都是 `[11]`，与原始 baseline 一致，每次选中层都调用一次 routed MoE。

## MoE forward 顶层

| 阶段 | 中位耗时 | 占 MoE forward |
| --- | ---: | ---: |
| shared expert MLP | 0.915 ms | 4.2% |
| router projection | 0.095 ms | 0.4% |
| top-k 选择 | 0.123 ms | 0.6% |
| **routed experts 模块** | **20.206 ms** | **93.6%** |
| 其余：shared/routed 相加、reshape、Python/模块调度等 | 0.150 ms | 0.7% |
| **MoE forward** | **21.584 ms** | **100%** |

MoE forward 六次范围为 **21.224–21.640 ms**。同一 run 的完整 KDA decoder layer 中位数为 **31.217 ms**；layer 六次范围较宽（30.467–52.852 ms），但 MoE 时钟本身稳定。此前未做 MoE 内部分段插桩的单层诊断 MoE 为 21.88 ms、routed 为 20.75 ms；两次独立模型加载的差值不能解释成性能收益。

## routed experts 内部

| 阶段 | 中位耗时 | 边界 |
| --- | ---: | --- |
| 输入检查、top-k 类型转换、索引缓冲初始化 | 0.039 ms | C++ 函数入口到开始 expert 排序 |
| 按 expert 排序、32-token 对齐 | 0.072 ms | `moe_align_block_size` |
| 中间工作区分配 | 0.024 ms | 排序后到两个 GEMM 前 |
| **GEMM1 + SiLU×up** | **9.406 ms** | 第一轮并行 GEMM 和 tile 内激活 |
| **GEMM2 + 路由权重乘法** | **6.741 ms** | 第二轮并行 GEMM 和结果回填 |
| 8 路 expert 输出归并 | 0.126 ms | `intermediate_cache2.sum(dim=1)` |
| C++ 内部其余调度 | 0.005 ms | 阶段时钟与函数计算结束之差 |
| **C++ 函数返回/临时张量释放** | **3.607 ms** | 外层 C++ wrapper 时钟减函数 return 前时钟 |
| Python op 派发/提取阶段时钟 | 0.053 ms | Python op wall 减 C++ wrapper |
| routed 模块外围 | 0.129 ms | 模块 hook wall 减 Python op wall |
| **routed experts 模块** | **20.206 ms** | 包含上述全部 |

两个 GEMM 合计约 **16.15 ms**，占 routed 模块约 **80%**；函数返回阶段约 **3.61 ms**，占约 **18%**。C++ return 前总时钟为 **16.405 ms**，包含准备、排序、两轮 GEMM 和归并；整个 C++ wrapper 为 **20.027 ms**。这两层时钟来自同一次调用，返回差值是逐次相减后再取中位数，范围 **3.419–3.836 ms**。

## 返回开销的解释与边界

该 BF16 op 每次创建并触碰约 **61.5 MiB** 的 `buffer2`：第一轮输出 `[8192,1024]` 为 16 MiB，第二轮待归并输出 `[8192,2304]` 为 36 MiB，64 线程的输入 gather 缓冲为 9 MiB，FP32 tile 缓冲为 0.5 MiB。这些局部张量在函数返回时销毁。另做的同 Docker、同 61.5 MiB 大小的“写满后释放”探针，中间八次释放的中位数约 **3.82 ms**，与 C++ 返回差值接近。故**临时张量释放是最可能的主要来源**；这段时钟也包含 C++ return 与其他局部对象析构，尚未对 allocator 单独插桩。0.024 ms 的“分配”只量到了创建阶段，不能据此认为完整生命周期只花 0.024 ms。

从当前 profile 可以确定：主要成本集中在两轮 expert GEMM 和大工作区退出。重用工作区是值得做的候选实验，但这 **3.61 ms 不是已经取得或保证能取得的收益**；需保持同一模型加载、输出一致并做 A/A 与配对 A/B。

## 复查

- 镜像：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；A3B revision：`e1df551a447157d4658b573f9a695d57658590e9`。
- 隔离插桩版 `moe.cpp` SHA256 `cc5859fb2789c0bd4ed246e8084adf831835c577df06a6f79cd39a23f0cce0b6`，二进制 SHA256 `d9411d0960420ea6093c3a49e6781277ceabeca5fba6ccd71c69c13a3b7661b1`。版本及完整命令见 status。
- [逐次汇总](evidence/a3b_moe_phase_20261129T010910Z/summary.json)、[原始 layer trace](evidence/a3b_moe_phase_20261129T010910Z/layer_trace.jsonl)、[运行状态](evidence/a3b_moe_phase_20261129T010910Z/status.json)。
- [插桩源码](evidence/moe.cpp)、[C++ wrapper](evidence/profile_extension.cpp)、[构建脚本](build_extension.py)、[对照结果](evidence/test_extension.json)、[缓冲释放探针](evidence/buffer_release_probe.json)。

本次没有任何七指标配对收益结论。单层绝对诊断为 prefill-kernel（recurrence）**3.716 ms**、prefill-KDA-layer **31.217 ms**；e2e-prefill、decode-kernel、decode-KDA-layer、e2e-decode、e2e-total 均为 N/A。
