# A3B 固定实现 serving 复核：每个进程只执行 O 或 T

## 为什么重测

原三路径 ablation 在同一个服务进程内按**请求**切换 G/O/T；后来的顺序诊断探针甚至在同一个选定层 forward 前额外调用 O/T。诊断探针用于观察首调用效应，其后续调用会被预热，不能作为正式加速比。这里按每个新服务进程固定一种实现复测，检查切换本身是否造成约 1.19× 与独立 core 约 1.4× 的差异。

## 方法

- 模型 Kimi-Linear-48B-A3B-Instruct，revision `e1df551a447157d4658b573f9a695d57658590e9`；与 [原三路径 serving 报告](REPORT_CN.md) 使用相同 Docker 镜像、SGLang CPU 路由、64 个绑定物理核和完整 C++ KDA graph 二进制（SHA256 `1db1c93f2919ac13cb96f590b774f7504691e7e3b759ea87485eb5483e51f5ea`）。
- 每个独立加载的服务进程从启动、3 次预热到 6 次正式请求，**始终只执行 head owner 或 head team 一种实现**。六个进程按 O0/T0/T1/O1/O2/T2 的顺序运行，测试期间暂停 `amx-explore`，结束后恢复。
- 8K 输入、batch 1、32-token 输出与原报告一致。每个请求在选定 layer1 执行两次 4K EXTEND 和 31 次 DECODE；关闭 radix cache。每个进程先取 6 个主请求的中位数，三组同序号进程做 O/T 比值，再取几何平均。A/A 是进程内 0/1、2/3、4/5 三对同实现请求的绝对差除以均值，在六个进程中取最大值。项目既定门槛为 5%。
- 另用相同方法运行 4K 输入作为几何控制。七指标定义沿用 [metric contract](../METRIC_CONTRACT.md)。所有 8K trace 均确认进程内只有该固定实现；六个进程的 32-token 输出 IDs 完全相同。

## 8K 七指标

表中毫秒是三个独立进程各自中位数的中位数；加速比是三个配对进程中位数比值的几何平均。因此表内 O/T 毫秒直接相除不一定恰好等于配对加速比。

| 指标 | O (ms) | T (ms) | O→T | 三组配对范围 | 最大 A/A |
|---|---:|---:|---:|---:|---:|
| prefill-kernel | 12.36 | 10.47 | **1.183×** | 1.173–1.191× | 9.7% |
| prefill-KDA-layer | 90.89 | 87.77 | 1.038× | 1.029–1.052× | 13.6% |
| e2e-prefill | 2662.78 | 2560.46 | 1.043× | 1.039–1.048× | **3.1%** |
| decode-kernel | 1.53 | 1.48 | 0.997× | 0.971–1.037× | 7.8% |
| decode-KDA-layer | 57.32 | 56.56 | 1.001× | 0.989–1.013× | 7.6% |
| e2e-decode | 2577.10 | 2545.36 | 0.991× | 0.978–1.012× | 8.8% |
| e2e-total | 5244.97 | 5109.27 | 1.015× | 1.009–1.027× | **4.5%** |

e2e-prefill 与 e2e-total 通过 5% A/A 门槛。prefill-kernel 的三组进程中位数均指向约 1.18×，但最大 A/A 为 9.7%，因此本轮 **1.183× 是复核结果，不是新增的正式过门槛数字**；原同进程按请求切换的 8K 实验为 1.188×、A/A 2.9%。decode 路径设计相同，decode 与 total 的微小差异不能归因于 team prefill。

4K 固定实现复核的 prefill-kernel 三组配对为 1.172×、1.133×、1.175×，几何平均 1.160×；其最大 A/A 达 19.7%，只用于方向判断。8K 的两次 4K 合计稳定性更好，但同样存在单请求尖峰。

## 结论与证据

**在同一进程按请求切换 O/T 不是收益从独立 core 的约 1.4× 降到真实 serving 约 1.19× 的原因。** 每个进程只执行一种实现后，8K prefill-kernel 仍为约 1.18×。这进一步把差异定位在独立 core 紧循环与完整 model forward 的运行条件之间；具体硬件事件仍不能由本实验单独归因。

可复算的 [8K 原始状态与逐层 trace](evidence/single_arm_8k/) 和 [8K 聚合 JSON](evidence/single_arm_8k/summary.json)，以及 [4K 聚合 JSON](evidence/single_arm/summary.json) 已从服务器拉回 Mac。本轮入口为 [固定实现 runner](run_single_arm_8k_serving.py)、[主机 Docker 脚本](run_single_arm_8k_host.sh) 与 [聚合脚本](aggregate_single_arm.py)。服务器原始报告位于 `/home/zhouyukun.zyk/agent-benchmark/projects/amx-auto-research/reports/kda_system/head_graph_ablation_20261201/`。
