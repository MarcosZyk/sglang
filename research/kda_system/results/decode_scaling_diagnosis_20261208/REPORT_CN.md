# B8 decode core scaling 异常诊断

后续已补齐定量成本与真实服务反事实：[线程组启动开销的定量诊断](../decode_overhead_20261208/REPORT_CN.md)。P48/P80入口阶段分别增加155/1373 μs，解释97.3%/99.5%的operator差值。以下保留第一阶段仅有生命周期证据时的报告，不覆盖原始样本。

已确认一个具体的运行时问题：前置 gate 投影的 `torch.bmm` 改变了共享 OpenMP 线程组，随后 KDA 需要重建 worker。真实 P80 调用覆盖全部 256 个 head 任务、使用 80 个不同物理核且每个 worker 单核绑定，但同一次调用新建了 16 个 worker。因此“任务并行正确”和“线程资源稳定复用”在当前实现中是两件事。

这个问题能解释原曲线中 64 核特殊、48/80 核容易退化的机制。现有诊断没有把总时延逐项分解为线程创建、唤醒、barrier 与计算时间，不能声称已定量解释全部退化。原 B8 数据保留，但暂停作为 kernel 计算扩展性的论文定稿，需先修复调用链中的线程组复用。

## 任务如何执行

[生产源码](../../native/decode.cpp) 的 FuseRow1 使用一个扁平的静态 OpenMP 循环：

```cpp
#pragma omp parallel for schedule(static)
for (int job=0; job<B*H; ++job) {
    int n=job/H, h=job%H;
    // conv_head -> operands -> recur -> norm
}
```

B8/H32 在每个 KDA 层、每个 decode batch step 对应一次 native 调用、一次 256-task parallel region；没有按 request 串行 launch 八个 team，也没有 head 内 nested OpenMP。每个任务独占其 request slot/head 的 conv state、recurrent state 和输出区域；重复活跃 slot 在入口拒绝。Base 分为 conv 256 task、recurrence 1024 个 V32 task、norm 256 task，阶段间有同步。

|物理核/worker 数|FuseRow1 每 worker 的 head 数|最忙 worker 的 head 数|
|---:|---:|---:|
|32|8|8|
|48|5–6|6|
|64|4|4|
|80|3–4；16 个 worker 做 4，64 个做 3|4|

48 比 64 慢的方向与任务量一致；异常的是 48 比 32 慢，以及 80 大幅退化。80 的最长静态任务链仍为 4 个 head，因此单凭任务几何也不能保证超过 64 核的加速。

两次真实 P80 warmup task audit 均核验：256/256 job 覆盖、80 worker、team size 80、80 个不同 CPU、每个 affinity mask 恰好一个 CPU。所有输出/state 逐位验证已在原扫描完成；本次独立 audit 版本另外与原生产版本核验，输出、conv state、recurrent state 逐位相同。功能检查未加载模型或计性能样本。

## 线程重建来自哪里

模型的 [forward_qkvbfg_fused](../../../../python/sglang/srt/models/kimi_linear.py) 在 KDA 前调用 `fused_fg_b_proj`；[ColumnParallelBatchedLinear.forward](../../../../python/sglang/srt/layers/linear.py) 使用：

```python
torch.bmm(input, self.weight.transpose(-1, -2))
```

真实 B8 的几何为 `[2,8,128] @ [2,128,4096]`；strides 分别为 `[128,12576,1]` 和 `[524288,1,128]`。按相同形状/strides 做无模型、无性能采样的 `KDA -> BMM -> KDA` 生命周期检查，读取实际 worker TID：

|核数|BMM 前 KDA worker|BMM 后仍存活的原 worker|下一次 KDA 新建 worker|
|---:|---:|---:|---:|
|48|48|44|4|
|64|64|64|0|
|80|80|64|16|

这里的“存活”是原 KDA worker TID 的交集，不是对 BMM 内部活跃 team size 的推测，不能把 48 核一行解释成“BMM 使用 32 个线程”。重新进入 KDA 后，任务覆盖及 CPU 绑定仍正确。

真实模型的 P80 audit 同样记录 16 个新 worker，ACTIVE/PASSIVE 都发生。这说明仅在启动时核验 worker 数和绑核，会漏掉后续算子改变线程组后的重复创建。该问题不属于 KDA 临时 tensor workspace 申请释放：主样本没有 workspace 扩容；生产 C++ 的 head 临时数组是固定栈空间，packed constants 和输出 buffers 由 runtime 缓存。

P48/P64 生命周期检查在恢复后的既有隔离容器中执行。P80 使用同镜像、同 venv 和项目的短时 `--rm --network=none` 功能容器，分配实际 80 个 CPU；没有施加全局性能隔离，也没有采集性能数据。它只能证明线程生命周期和绑定，不能作为 P80 latency 证据。

## 时延在哪里，等待策略能否解决

只追加了 P80 的 ACTIVE/PASSIVE 两个配置，各一次模型加载、四个预热请求、一组 A/C/A，固定原 B8/L128/O64 负载和完整 decode operator 计时范围。每个 arm 63 次实际 DECODE，首步 EXTEND 排除。task audit 只在一次 warmup，主数据使用原生产 native；额外记录 native 调用边界和服务核上的线程采样。以下是诊断数据，不替换原论文主表。

|P80 等待策略|实现|完整 operator μs|native 调用 μs|native 外 dispatch μs|
|---|---|---:|---:|---:|
|ACTIVE|Base|1696.824|1663.102|33.722|
|ACTIVE|FuseRow1|1397.243|1362.410|34.833|
|PASSIVE|Base|1165.928|1128.706|37.222|
|PASSIVE|FuseRow1|977.947|939.733|38.214|

Base 是该组 A1/A2 有效步均值的平均，FuseRow1 是 C 的有效步均值。同进程配对收益分别为 1.214×、1.192×；A/A 分别为 10.774%、0.348%，如实保留，无门禁删样本或重测。

主要延迟在 native 调用内，不能归因于 Python cache lookup 或新插桩的外层计时。PASSIVE 的候选 operator 比 ACTIVE 低约 30%，但仍为约 0.978 ms；原扫描 P64 为约 0.105 ms，单改等待策略不足以恢复正常量级。两种策略来自独立模型加载，这个比较用于诊断，不作为精确配对设计收益。服务总请求时间不是本次实验目标，也不由 operator 改善推导。

## 隔离与绑核复查

- 容器预留 compute 物理核的全部 SMT 兄弟，worker 每物理核只使用一个逻辑 CPU，服务/采样核另外预留。P80 共预留 168 个逻辑 CPU（80 compute + 4 support 物理核及其 SMT）。
- 原均衡交错 CPU 顺序、显式 OMP_PLACES、OMP_PROC_BIND=true、OMP_NUM_THREADS=OMP_THREAD_LIMIT=P 均存在。重新创建的实际 KDA worker 也保持正确的单核绑定。
- 宿主 root 和 amxexperiment.slice quota 为 -1，容器 CpuQuota=0（未设置）。其他容器暂停/恢复与实验前后 IPC/进程清理均通过。
- 原四档核数扫描与本次两次诊断的外部用户态线程 overlap 最大值均为 0。仍有 OS 内核线程的允许范围重叠；记录不能等同于测量每次 IRQ、频率或带宽，因此没有作“完全无系统噪声”的结论。
- ACTIVE 的 102 帧线程采样：宽 compute affinity 线程 CPU ticks 增量为 0，单核 compute 线程为 323931；PASSIVE 的 150 帧相应为 0/134854。不能把宽 affinity 的辅助线程视为已证实的抢核者。compute ticks 包含 spin 与整段模型工作，不能当成 KDA 有效计算利用率。
- 两组分别观察到 458/893 个线程身份（TID + start ticks），结合调用内新 worker 记录证明运行中线程生命周期不稳定；这些数量不代表同时运行的线程数。

隔离设置没有发现遗漏项。此前遗漏的诊断维度是运行时的 team/TID 变化：正确绑核并不能消除线程创建、销毁与等待成本。旧实验未明确等待策略、当前设置 ACTIVE 的差别已做最小对照；它是影响因素，不能作为全部解释。

## 结果保存和后续修复边界

[最终校验](final_sanity.json) 记录哈希复核及进程清理；[原始诊断索引](raw_manifest.json) 保存两次完整运行、isolation snapshot/audits/restoration、thread samples、layer/model trace、server log 与各自 SHA。[汇总](diagnosis_summary.json)、[audit 构建 receipt](audit_build_manifest.json)、[audit 数值核验](audit_validation.json)、三个 `bmm_rebuild_*.json` 保存具体证据。原生产 decode 源码和 binary SHA 与原 B8 扫描一致，没有覆盖生产实现。诊断功能默认关闭，生成 auditor 仅位于 ignored build/；未遗留模型、sampler 或功能容器。

下一步应修复前置 BMM 与 KDA 的共享线程组复用，再按原 kernel 边界采集核数扫描。候选包括不破坏线程组的 CPU gate projection 或稳定的 worker 执行机制；需要验证数值与总调用链效果。简单把 KDA 限到 44/64 worker 会减少实际计算核数，不能仍标成“48/80 核满并行”。

不能在 kernel 计时前插入 omp probe/额外 warmup，把重建成本移到计时外；那会改变指标而没有改善总工作。当前没有实施新的生产算法，也没有重复完整核数矩阵。

诊断复算在 Docker 中运行：
```sh
python /workspace/research/kda_system/bench/diagnose_decode.py \
  --summarize /workspace/research/kda_system/runs/decode_scaling_diagnosis_20261208 \
  --out /workspace/research/kda_system/results/decode_scaling_diagnosis_20261208/diagnosis_summary.json
```
生命周期工具使用 `--bmm-rebuild --cores P --capture /path/to/decode.pt --out /path/to/result.json`；需已有 audit build、实际 P 个可用 CPU 和原 B8 fixture。fixture 路径和 SHA 见原 B8 结果 manifest。上面的 --summarize 命令只处理已有数据，不加载模型。
