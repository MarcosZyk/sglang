# 固定 64 物理核的 decode batch 扫描

五档均完成。CPU-native FuseRow1 相对 GPU-design CPU Base 的直接配对收益为 1.108×–1.215×，B8 最大；B16 的收益回落到 1.141×。收益没有随 batch 持续提高。本轮只建立负载曲线，未增加阶段插桩或原因诊断，下一步方向由用户根据本表决定。

## 主结果

单位：μs / 实际 DECODE batch step，包含整个 batch 的 KDA operator 和 dispatch，不除以 B。两列均在同一 AMX CPU 上计时；GPU-design 指保留 GPU 计算设计的 CPU baseline，并非 GPU 硬件 latency。

|Batch|GPU-design Base|CPU-native FuseRow1|直接配对收益|A/A median / max|
|---:|---:|---:|---:|---:|
|1|69.117|62.306|1.108×|0.605% / 1.866%|
|2|75.765|63.035|1.203×|0.702% / 0.876%|
|4|93.366|79.701|1.173×|1.335% / 3.035%|
|8|114.677|94.591|1.215×|1.042% / 1.472%|
|16|159.779|139.711|1.141×|0.129% / 0.672%|

候选三个请求的 DECODE 均值范围分别为 61.517–62.709、62.981–64.121、79.595–79.938、94.402–96.108、138.689–140.888 μs。A/A 和范围只描述本次运行，不作为置信区间或重测门禁。全部 2835 个主 DECODE step 均小于 1 ms，未删样本、未重采样。

Base 的 conv、recurrence、gated norm 分三阶段执行，recurrence 沿 value 维划分四个 V32 tile，保留 GPU tile-first 设计。FuseRow1 按整 head 融合，preparation 只算一次，逐行消费 recurrent state。二者共用数值修复、持久 workspace、Intel OpenMP 常驻 worker 和绑核配置；这些公共修复不计入设计收益。

## 固定负载与环境

Kimi-Linear-48B-A3B-Instruct、TP1、H32/D128、BF16 input、FP32 conv/recurrent state。每 request 输入 128 token、输出 64 token，greedy、ignore EOS、prefix cache=0，prefill 固定 S3。使用 inputs/prompts_b16.json 的前 B 条不同输入，与之前 B8 core scaling 同口径。

计时边界为 Layer 1 完整 decode KDA operator 及 dispatch：conv/SiLU、gate/beta/QK norm、recurrence、gated norm；投影、layer/MoE、整 model 时间不进入主表。decode_cost_diagnostics、decode_diagnostics、capture 均关闭，未修改生产 native/runtime。

Intel Xeon 6982P-C，单 socket、120 物理核、SMT2、OS 单 NUMA 节点。固定 64 计算 worker，按既有 8/48/88 起始的均衡交错顺序逐核绑定，每 worker 仅一个逻辑 CPU。容器预留这些物理核的全部 SMT 兄弟，辅助服务核独立。实际 worker CPU 集合为 8–29、48–68、88–108。

```text
openmp_runtime=iomp
LD_PRELOAD=/opt/.venv/lib/libiomp5.so
OMP_NUM_THREADS=OMP_THREAD_LIMIT=MKL_NUM_THREADS=64
OMP_WAIT_POLICY=ACTIVE
KMP_AFFINITY=disabled
KMP_HOT_TEAMS_MAX_LEVEL=1
KMP_HOT_TEAMS_MODE=0
```

## 采样、正确性与恢复

一次模型加载，在同一进程中完成五个 batch。每档 Base/FuseRow1 各两次预热，再各三组 A/C/A，每臂一次请求；共 20 个预热请求、45 个主请求。每请求使用 63 个实际 DECODE 步的均值，首步 EXTEND 排除。模型加载、预热与采样段共 385.2 秒，未使用多加载或三 block。

Base 绝对值取三组 (A1+A2)/2 的中位数，候选取三个 C 的中位数；收益取三组 (A1+A2)/(2*C) 的中位数，不能由两列绝对中位数相除替代。逐条 trace 重算均值与请求记录一致。

每档所有主请求输入/输出 token IDs SHA 相同，真实 batch、步数、cache 状态均通过检查。主 DECODE 的持久 workspace 扩容、decode packs/workspace allocations 和 activation pool misses 为零，worker 顺序与逐核 affinity 通过检查。

功能检查复用已保存的真实 B8 DECODE fixture：B1/2/4 取前 B 条，B8 原数据，B16 复制两份 B8 输入并分配独立可变 state slot。Base/FuseRow1 从相同 fresh state 出发，五档的 output、conv state、recurrent state 均逐位一致且有限，稳态 workspace 增长为零。该检查验证构造输入上的批量任务与算术一致性，不声称已经比较 B16 完整服务中间 tensor；服务 token IDs 一致性另有原始记录。功能检查使用同一 iomp 库、PASSIVE，不加载模型、不采性能数据。

所有运行、功能检查和分析都在 Docker。外部 userspace overlap 最大值为 0，恢复无错误和 affinity mismatch，三容器 cpuset/paused 状态与本组 snapshot 一致。最终无残留模型进程，实验锁释放，30000 端口空闲，raw 归档 SHA 核验通过。生产 decode.cpp 和 .so 与上一轮完全相同，SHA 见 final_sanity.json。

## 保存与复算

独立分支：research/amx-kda-decode-batch64-iomp-20261208。实验配置提交 5ffaf823df；导出工具提交 52292a1cd8。原生产代码未改，此轮未 push GitHub。

- [kernel_batches.csv](kernel_batches.csv)、[kernel_batches.json](kernel_batches.json)：主表。
- [kernel_pairs.csv](kernel_pairs.csv)：三组直接配对。
- [kernel_table.tex](kernel_table.tex)：论文表格。
- [kernel_step_distribution.json](kernel_step_distribution.json)：全部有效步骤的分布。
- [numerical_validation.json](numerical_validation.json)、[provenance.json](provenance.json)、[final_sanity.json](final_sanity.json)：数值、代码、环境与恢复证据。
- [raw_manifest.json](raw_manifest.json)、raw_p64.tar.gz：一次完整运行的原始请求、trace、日志、隔离与恢复记录；共享 fixture 只引用原路径和 SHA，不重复保存大 tensor。

在 AMX 容器 /workspace 下复算：

```sh
LD_PRELOAD=/opt/.venv/lib/libiomp5.so KMP_AFFINITY=disabled \
KMP_HOT_TEAMS_MAX_LEVEL=1 KMP_HOT_TEAMS_MODE=0 \
OMP_NUM_THREADS=64 OMP_THREAD_LIMIT=64 MKL_NUM_THREADS=64 \
OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 AMX_KDA_ENABLED=0 \
/opt/.venv/bin/python research/kda_system/bench/analyze.py \
  research/kda_system/runs/decode_batch64_iomp_20261208/p64/load0 \
  --decode-export research/kda_system/results/decode_batch64_iomp_20261208 \
  --capture research/kda_system/runs/decode_core_scaling_b8_20261208/p32/load0/captures/l0_s1/decode.pt
```
