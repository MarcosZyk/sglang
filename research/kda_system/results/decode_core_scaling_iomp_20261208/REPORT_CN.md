# 最新 B8 decode kernel 核数扫描（常驻 worker）

四档已完成并通过数值、输入/输出、workspace、绑定与恢复验收。当前 64 核最快：FuseRow1 为 97.177 μs，比 32 核低 24.9%（1.331× 扩展收益）。48 核比 32 核慢 2.8%，80 核比 64 核慢 46.1%；曲线仍不单调。此前 80 核的毫秒级线程重建异常没有复现。

## 结果

单位为 μs / 实际 B8 DECODE batch step，不除以 8。Base 和 FuseRow1 都是在同一 AMX CPU 上运行的实现；Base 为三阶段迁移实现，FuseRow1 为整 head 融合实现。

|物理核数|Base|FuseRow1|同核数直接配对收益|FuseRow1 相对 32 核扩展|A/A median / max|
|---:|---:|---:|---:|---:|---:|
|32|148.509|129.350|1.150×|1.000×|0.421% / 0.518%|
|48|150.348|132.971|1.133×|0.973×|0.537% / 0.573%|
|64|115.497|97.177|1.179×|1.331×|0.917% / 0.979%|
|80|157.081|142.012|1.112×|0.911×|0.752% / 0.878%|

三个候选请求的 DECODE 均值范围分别为 128.521–129.843、131.329–133.154、96.667–97.990、140.997–142.043 μs。范围和 A/A 仅作描述，不是跨加载置信区间，也未用于删样本或重测。

本轮全部 2268 个有效主 DECODE 步均没有超过 1 ms 的 kernel 样本。完整逐步分布见 [kernel_step_distribution.json](kernel_step_distribution.json)。

## 负载、配置和计时

固定 Kimi-Linear-48B-A3B-Instruct、TP1、BF16 输入、FP32 conv/recurrent state、H32/D128；B8、每条输入 128 token、输出 64 token、greedy、忽略 EOS、无 prefix cache，prefill 固定 S3。使用 inputs/prompts_b16.json 的前八条不同 prompt，沿用原扫描的真实服务请求上下文。

kernel 指 Layer 1 的完整 decode KDA operator 及 dispatch：conv/SiLU、gate/beta/QK norm、recurrence、gated norm；排除投影、layer/MoE 和整 model 时间。本轮关闭 decode_cost_diagnostics 和 decode_diagnostics，使用生产 native，没有逐 worker cost/task 插桩。上轮约 140.8/146.1 μs 的分段诊断值未混入本表。

Intel Xeon 6982P-C，单 socket、120 物理核、每核两个 SMT 逻辑核、OS 单 NUMA 节点。P=32/48/64/80，按既有 8/48/88 起始的三组 CPU 均衡交错顺序绑定；每个计算 worker 一个物理核的单逻辑 CPU，容器预留其全部 SMT 兄弟，辅助服务用独立保留核。

四档均使用相同的常驻 worker 配置：

```text
openmp_runtime=iomp
LD_PRELOAD=/opt/.venv/lib/libiomp5.so
OMP_NUM_THREADS=OMP_THREAD_LIMIT=MKL_NUM_THREADS=P
OMP_WAIT_POLICY=ACTIVE
KMP_AFFINITY=disabled
KMP_HOT_TEAMS_MAX_LEVEL=1
KMP_HOT_TEAMS_MODE=0
```

实际绑定由现有 native bind_ordered 完成，BMM 保持正常并行。共享 Intel runtime 的机制、ELF 绑定证据和剩余入口成本见 [常驻 worker 验证](../persistent_workers_20261208/REPORT_CN.md)。这项公共修复同时用于 Base/FuseRow1，不能计为整 head 融合的算法设计收益。

## 采样和正确性

每档只启动一个独立模型进程。Base/FuseRow1 各两次预热，然后沿用原扫描的三组 A/C/A、每臂一次请求。每请求使用 63 个实际 DECODE 步的均值，首步 EXTEND 排除。三组配对属于同一次加载，没有三个加载、三个 block 或第二轮核数扫描。

绝对 Base 时间为三组 (A1+A2)/2 的中位数，候选为三个 C 的中位数；同核数收益取三个 (A1+A2)/(2*C) 的中位数，不用两个绝对中位数相除替代直接配对。不同核数来自独立进程，扩展比是绝对时延比较。

总计四次成功模型加载、12 组直接配对、36 个主请求、2268 个有效 DECODE batch step。全部 arm/核数输入与输出 token IDs SHA 相同；实际 B8、步数、无 cached tokens 均通过。主 DECODE 的持久 workspace 增长、decode packs/workspace allocations、activation pool misses、MoE reserve 为零。逐条 trace 重算请求均值与 raw_samples 一致。

复用同一份已保存的真实 B8 DECODE fixture，32/48/64/80 OpenMP 线程下的 Base/FuseRow1 输出、八个活跃 slot 的 conv state/recurrent state 均与 Base/P32 逐位一致且有限，稳态 workspace 增长为零，共八项核验通过。功能检查使用相同预加载 iomp 库，PASSIVE 等待策略，不加载模型、不采性能样本，不声称功能线程数等于隔离物理核性能实验。

## 隔离、代码与解释范围

所有运行和复算在 Docker。每档运行前排除旧服务/IPC、固定 CPU 预留和绑定，结束后清理本组服务并验收宿主 affinity、容器设置恢复。全部外部 userspace overlap 最大值为 0，恢复无错误或 affinity mismatch；未触发启动失败、A/A 重跑或数据协调接纳。最终无残留模型进程，实验锁释放、30000 端口空闲。

生产 native/decode.cpp 与 .so SHA 和原 B8 扫描相同，分别为 e6c5848f5044ab2040aedb6db184858ba479e852a76c6bfbbc510f348f7b5018、dd5ea4054343f77713bc559bcb230e4afa63de65ff62f0aec5fd6a9821d6b810。iomp 库 SHA 为 31023e22f5705be758d3c4460674b6766f4b6c0b223a2ad5f9ca3e2bb2a82fe9。实验代码源提交 40084631f3，分支 research/amx-kda-decode-scaling-iomp-20261208；原生产分支、旧扫描和诊断结果保留。

256 个 whole-head 任务在四档的最长静态任务链分别为 8、6、4、4 个 head。80 核不会缩短相对 64 核的最长链，并仍有较大的 runtime 入口成本。此前分段诊断已测到这个机制，但本轮没有阶段插桩，因此不将本轮全部 44.8 μs 差值冒称为已独立量出的派发成本。结果支持“当前负载 64 核最优”，不支持“增加核数 latency 必然下降”。

## 文件与复算

[kernel_scaling.csv](kernel_scaling.csv) / [JSON](kernel_scaling.json) 为四档汇总；[kernel_pairs.csv](kernel_pairs.csv) 为直接配对；[kernel_table.tex](kernel_table.tex) 可用于论文表格；[numerical_validation.json](numerical_validation.json)、[provenance.json](provenance.json)、[final_sanity.json](final_sanity.json) 保存完整验收和标识；[raw_manifest.json](raw_manifest.json) 索引四个完整原始归档及共享 fixture，附 SHA。

Docker 内复算：

```sh
LD_PRELOAD=/opt/.venv/lib/libiomp5.so KMP_AFFINITY=disabled \
OMP_NUM_THREADS=80 OMP_THREAD_LIMIT=80 MKL_NUM_THREADS=80 \
OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 \
python /workspace/research/kda_system/bench/summarize_decode_scaling.py \
  --run-root /workspace/research/kda_system/runs/decode_core_scaling_iomp_20261208 \
  --dest /workspace/research/kda_system/results/decode_core_scaling_iomp_20261208 \
  --source-commit 40084631f3 \
  --capture /workspace/research/kda_system/runs/decode_core_scaling_b8_20261208/p32/load0/captures/l0_s1/decode.pt
```
