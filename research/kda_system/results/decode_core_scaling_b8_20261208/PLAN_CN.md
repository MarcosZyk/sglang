# B8 decode kernel 核数扩展

问题：当前 Base / FuseRow1 完整 decode 算子在固定 B8 负载下，32/48/64/80 物理核的绝对 latency 与直接设计收益如何变化。

基线代码提交：1b490de0ee9547274c160a99165c626b50bcd1ca。实验分支 research/amx-kda-decode-scaling-20261208。native 与 runtime 不修改。

固定 Kimi-Linear-48B-A3B-Instruct、BF16、TP1、H32/D128、FP32 recurrent/conv state；使用 inputs/prompts_b16.json 前八条不同 prompt，各 128 tokens；64 输出 tokens，temperature=0、ignore_eos=true、无 radix cache、unchunked prefill，prefill 固定 S3。

计时沿用 METRIC_CONTRACT.md 的 decode_operator_ms：完整 conv/SiLU、gate/beta/QK norm、recurrence、gated norm 和同步 dispatch，排除投影。每臂一个 B8 请求，取 63 次实际 DECODE 步的均值；首步 EXTEND 排除。只输出 kernel 主表（CSV / LaTeX）。原始现有服务 trace 会保留其他时钟用于核验执行几何，不进行额外 layer/model 实验。

每档一次独立模型进程，预热 Base/FuseRow1 各两次，然后三组 A/C/A；只扫描一轮 32→48→64→80。使用现有 run_isolated.sh / run_once.py，不增加 replicate block、模型重载或 A/A 门禁复跑。四档预计约 15–25 分钟，各档最多 1200 秒；四档完成且输入/输出、workspace、隔离恢复核验通过后停止。

物理 worker 按三个既有 CPU 分组交错排列；容器预留所选物理核的全部 SMT 兄弟以及服务核，compute worker 每物理核只绑一个逻辑 CPU。固定 OMP_NUM_THREADS=OMP_THREAD_LIMIT=P、OMP_PROC_BIND=true、显式 OMP_PLACES、OMP_WAIT_POLICY=ACTIVE，MKL=P、OpenBLAS/NumExpr=1。环境使用当前清洁实验标准；旧 20261204 数据的未隔离、按编号排序绑定、unset wait policy 不混入新主表，不能将新旧绝对差异全部归因于 kernel 改动。

B8 的 FuseRow1 有 256 个 whole-head 任务，Base recurrence 有 1024 个 V32 任务；报告实际 worker 映射与任务几何，不把分到任务等同于测得 100% 核利用率。

直接设计收益：每组 (A1+A2)/(2*C)，三组取中位数。绝对时延：Base 取三组 (A1+A2)/2 的中位数，FuseRow1 取三个 C 的中位数。对 32 核归一化是不同核数、不同加载进程的绝对时延比较，不是直接 A/C/A。

A/A median/max 如实记录，原始样本不删。捕获首档预热的 B8 输入，完成扫描后只做一次离线数值核验（各核数 Base/FuseRow1 输出、conv state、recurrent state），不加载模型、不计性能样本。记录捕获 SHA、源码/二进制/镜像/模型标识与前后环境恢复。
