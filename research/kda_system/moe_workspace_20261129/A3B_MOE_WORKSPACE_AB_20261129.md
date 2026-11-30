# A3B prefill MoE 工作区复用：实现与配对验证（2026-11-29）

## 实现

针对 SGLang 0.5.22 的 BF16、未量化 Intel AMX routed MoE 路径，在隔离编译的 `fused_experts_cpu` 中，将每次调用创建并释放的 int32 索引缓冲和 int8 数据缓冲改为调用方持有；保留原来的 expert 排序、两轮 AMX GEMM、激活、路由权重和归并代码。模型构造时按 serving 的 `max-prefill-tokens=4096` 预分配并触碰内存；A3B 的 26 个 routed MoE 层按顺序共用同一工作区。容量、线程数或并发使用不满足约束时立即报错。该优化通过独立 op 与 opt-in serving 插件启用，不改安装的 SGLang 二进制，也不改 KDA core。

预留容量为数据缓冲 **228,065,280 B（217.5 MiB）**、索引缓冲 **240,584 B**，每个模型进程一份。A1/A2 对照和 B 候选在同一模型加载时都持有这份预留内存；A1/A2 仍调用原 SGLang op，B 调用复用工作区的隔离 op。预分配成本发生在模型构造期，不计入以下稳态请求时延。

## 实验与正确性

- 真实 SGLang A3B serving，选中 KDA decoder layer1；batch 1，输入 1024 token，输出 1 token，64 个不同物理核，禁用 radix cache。每个独立模型加载先做 2 轮 A/B 预热，再做 6 组 **A1–B–A2**。共 3 次模型加载、54 个测量请求。共享机器没有 CPU 隔离。
- 每组以 A1/A2 时钟均值作为 baseline；每个进程先对 6 组求均值和配对比值，再对 3 个进程的比值取几何平均。表中 baseline/candidate ms 是各进程均值的中位数。每行的两个中位数之商不必等于配对加速比。
- BF16 小样例在 64、128、32、128 token 连续复用时与原 op **逐位一致**，最大绝对误差 0；容量不足被拒绝。54 个真实请求的输出 ID 均为 `[11]`。每次选中层 prefill 均调用一次 KDA operator 和一次 routed MoE；每次 B 请求调用 26 次候选 MoE op。三次模型加载内工作区均只预留一次，指针跨层及请求稳定，没有 forward 内扩容。
- 三轮的实测 trace 都是 `EXTEND`；本实验没有 decode forward。TTFT 从提交 HTTP 请求到首个 SSE token，E2E 到流结束；单请求 cohort 满足项目七指标口径。

## 七指标结果

| 指标 | Baseline ms | 候选 ms | 配对加速比 | 三个进程范围 |
| --- | ---: | ---: | ---: | ---: |
| prefill-kernel | 3.655 | 3.785 | 0.986× | 0.914–1.070× |
| prefill-KDA-layer | 38.309 | 23.111 | 1.640× | 1.574–1.767× |
| e2e-prefill | 937.078 | 629.195 | 1.516× | 1.399–1.673× |
| decode-kernel | N/A | N/A | N/A | 未采样 decode |
| decode-KDA-layer | N/A | N/A | N/A | 未采样 decode |
| e2e-decode | N/A | N/A | N/A | 仅输出 1 token |
| e2e-total | 937.173 | 629.286 | 1.516× | 1.399–1.673× |

这里的 prefill-kernel 是选中层的 **KDA recurrence core**，未修改，0.986× 落在共享 CPU 波动范围。prefill-KDA-layer 是该 decoder layer 的完整 inclusive forward，包含 attention、norm、残差及 MoE。三轮的 E2E A1/A2 比值为 **0.980–0.996**；layer 的 A1/A2 比值为 **0.820–0.996**，表明局部 attention 阶段波动更大，应以端到端和 MoE 时钟共同判断收益。

## MoE 与完整模型的补充时钟

| 边界 | Baseline ms | 候选 ms | 配对加速比 | 三个进程范围 |
| --- | ---: | ---: | ---: | ---: |
| 选中层 routed MoE C++ op wall | 20.114 | 8.456 | 2.411× | 2.379–2.431× |
| 选中层 MoE forward | 21.573 | 9.895 | 2.213× | 2.180–2.238× |
| 完整模型 prefill forward | 929.825 | 622.368 | 1.523× | 1.403–1.684× |

完整模型 forward 三轮分别节省 **307.5、306.3、315.7 ms**。选中层 routed op 每次约节省 11.7 ms；将它按 26 层外推约 303 ms，与全模型的量级相符，但各层 op 时钟未单独累计，不能把这个外推当作精确归因。

先前 profile 的 C++ 返回阶段约 3.61 ms 是**候选优化前的局部诊断**，不等于本次约 11.7 ms 的实测 op 差值。本次收益包含取消反复分配/释放，以及缓冲复用可能带来的内存局部性变化；没有单独分离 allocator、cache 和编译产物因素。两轮 GEMM 的算法与代码保持原样，GEMM 优化留给下一阶段。

## 复现与边界

- Docker 镜像 digest：`sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503`；A3B 模型 revision：`e1df551a447157d4658b573f9a695d57658590e9`。
- 生成的候选 `moe.cpp` SHA256：`d28fb3d7200bae181e18e1e3f7492d614aefd9103da2ef3254d84fe335414031`；二进制 SHA256：`902583d30cac639fd6a6c3f5fe8141b58028e90a42ed907b85ed0e2c95fc3b55`。所有源码哈希、启动命令、亲和核、逐请求时钟与输出见 [status](evidence/a3b_ab_20261129T012614Z/status.json)、[summary](evidence/a3b_ab_20261129T012614Z/summary.json)、[三轮原始 trace](evidence/a3b_ab_20261129T012614Z/load_0/layer_trace.jsonl)（另有 `load_1`、`load_2`）。
- [工作区实现](runtime.py)、[C++ 构建脚本](build_extension.py)、[生成的 MoE 源码](evidence/moe.cpp)、[注册源码](evidence/workspace_extension.cpp)、[逐位一致性结果](evidence/a3b_ab_20261129T012614Z/test_extension.json)、[A/B runner](run_a3b.py)、[汇总脚本](analyze.py)。
- 本实现只验证 A3B BF16 未量化路径和 1024-token prefill；4,096-token 容量按源码公式预留并检查，但没有在此实验中测时。K3、量化 MoE 与 decode 的收益均未测。独立 serving 插件已完成启动导入检查，实际 serving 的性能数字来自上述带选中层插桩的进程。
