# B8 decode scaling 额外耗时的定量原因

已定量确认：P48/P80 的异常主要发生在 OpenMP 线程组启动阶段。前置 gate BMM 改变共享 team 大小，KDA 再进入 P-worker parallel region 时需要重建线程组。真实服务对照中，P48 的额外 operator 时间为 159.322 μs，其中入口阶段增加 155.029 μs（97.3%）；P80 相应为 1379.549/1373.271 μs（99.5%）。各 worker 的实际工作时间几乎相同，返回同步只占几微秒。

这次补齐的是“耗时及因果对照”，生产 KDA 实现没有改变。诊断对照通过固定外层 team 内执行 BMM 来改变前置线程生命周期；它使 BMM 更慢，因此不能把 KDA 时间下降直接当成可发布的优化收益。

## 真实服务中的成本闭合

固定原 B8/L128/O64、H32/D128、BF16/FP32 state、TP1、相同模型/输入、相同 CPU 顺序和 ACTIVE。每档一次模型加载、一组 A/C/A；A=FuseRow1，C=相同 FuseRow1 加 guarded BMM，每臂一次请求、63 个实际 DECODE 步，首步 EXTEND 排除。只有 P48/P80 两档模型实验；P64 使用此前正常的服务结果和本次无模型微诊断作参照，没有额外加载 P64 模型。

下表使用完整 operator（包含 dispatch，排除 gate 投影）有效步均值。A 为 A1/A2 共126步均值，C为63步均值；二者在同一进程直接比较，全部原始样本保留。

|物理核数|原 BMM→FuseRow1 operator μs|固定 team 对照 operator μs|operator 差值 μs|parallel 入口差值 μs|入口解释的差值比例|
|---:|---:|---:|---:|---:|---:|
|48|291.665|132.343|159.322|155.029|97.3%|
|80|1511.918|132.369|1379.549|1373.271|99.5%|

对照后的约132 μs回到用户给出的约120 μs正常量级。这里两臂均有相同的逐 worker 插桩，绝对值只用于诊断，不作为新论文主表，也不与原生产无插桩时钟混用。原扫描的 P64 FuseRow1 为104.971 μs；原P48/P80为275.736/1479.925 μs，本次复现了同量级异常。

逐项分段，单位均为 μs：

|核数/路径|发起 parallel 至最晚 worker 进入|最后入场至最后工作完成|最后工作完成至 parallel 返回|native 边界内其余部分|native 外 dispatch|完整 operator|
|---|---:|---:|---:|---:|---:|---:|
|48 原路径|164.987|64.886|1.382|28.915|31.496|291.665|
|48 固定 team|9.958|65.532|1.078|26.433|29.342|132.343|
|80 原路径|1391.804|51.855|3.482|32.026|32.751|1511.918|
|80 固定 team|18.533|52.506|1.441|30.334|29.555|132.369|

这些列组成一条完整时间轴，和为 operator 时间（四舍五入会有微小差别）。第一列不是“所有 worker 工作时间之和”，其中允许早到 worker 与入口过程重叠；第二列是最晚入场之后的尾段工作。native 边界内其余部分包含绑定调用的 dispatcher/参数检查等，未把它全称为 C++ 数学计算。

另一个独立观察是各 worker 的最大工作时长：P48 原/对照为65.394/66.147 μs，P80为53.870/54.121 μs，几乎不变。原路径下早期和末尾 worker 的平均到场时间也几乎相同：P80前64个/后16个为1389.757/1390.285 μs。线程组在开始任务前整体延迟，随后 head 计算正常。

P80原路径126/126个主步骤均超过1 ms，逐步中位数1259.686 μs，最大17034.532 μs，2个超过10 ms。对照中位数130.228 μs；中位数差值中约99.3%仍落在入口阶段。因此结论也适用于典型步骤，不能用少数尖峰解释全部退化。P48原路径中位数286.285 μs，对照130.535 μs；中位数差值约95.8%落在入口阶段。

A/A仅作描述：P48为2.850%，P80为2.027%；没有依门禁删样本、重测或追加block。配对 operator 比值2.204×/11.422×只是诊断反事实的比值，不计为生产设计收益。

## 空 parallel region 直接测到同量级运行时开销

无模型微诊断在同样隔离/绑定的P48/P64/P80各执行一个进程、一轮固定交错采样。KDA使用同一真实B8 fixture；BMM使用相同形状/strides和固定seed生成的BF16数据，输出持久分配。每个算法/路径128个生产native样本，另每个操作/路径16个插桩分段样本；生产采样每路径初始化8次按预先规则排除。没有重复模型加载或replicate block。

|核数|稳态空 region μs|BMM后空 region μs|增量 μs|固定 team BMM后空 region μs|
|---:|---:|---:|---:|---:|
|48|16.748|138.018|121.270|19.029|
|64|20.972|20.514|-0.458|24.843|
|80|28.356|805.361|777.004|29.109|

空region没有conv、state读写、recurrence或norm，仍在P48/P80复现了额外开销；P64没有这种增量。独立生产 FuseRow1 微样本的稳态→BMM后时间为50.384→179.406 μs（P48）、48.080→51.424 μs（P64）、48.544→785.907 μs（P80）。Base同样退化，P48额外约115 μs、P80约773 μs，说明该问题不是FuseRow1算术独有。

微诊断的state较热，所以绝对时延低于真实服务，入口开销也不能跨上下文视为固定常数。真实服务已直接量出P48约155 μs/P80约1373 μs的入口增量，不能用微诊断的121/777 μs代替它。最初微诊断不足以闭合原服务绝对时延，这正是补两档服务对照的原因。

此前[worker生命周期检查](../decode_scaling_diagnosis_20261208/REPORT_CN.md)已记录BMM前后P48保留44/48个原worker、下一次KDA新建4个；P64保留64/64、无重建；P80保留64/80、新建16个。P80真实服务调用也已验证新建16个。该事实与本次空region及真实服务入口时间相互支撑。

测到的155/1373 μs应称为线程组重建及启动同步开销，不能冒称每次 `pthread_create` 的独立耗时；本次没有逐系统调用剖分。已经可以把异常定位在入口阶段并通过反事实消除，继续细分pthread栈初始化等属于后续修复定位，不影响当前主因判断。

## 如何改变机制，以及是否只把开销挪走

诊断对照在目标Layer1的BMM周围保持一个P-worker外层region：

```cpp
#pragma omp parallel
{
    #pragma omp master
    { at::bmm_out(out, x, w); }
}
```

其余worker等待该BMM完成。这会改变嵌套并行的执行方式，保持外层team供后续KDA复用。KDA任务、数学计算、输入形状和CPU映射保持相同；没有在KDA计时前插入一个另行计时外的omp probe来隐藏成本。BMM及KDA均计时，projection输出提前持久分配。

|核数|原BMM μs|对照BMM μs|原BMM+KDA时间之和 μs|对照BMM+KDA时间之和 μs|
|---:|---:|---:|---:|---:|
|48|117.761|379.023|409.426|511.366|
|80|115.804|420.615|1627.721|552.984|

P48虽然KDA减少159 μs，但BMM增加261 μs，合计恶化约102 μs。因此此对照不适合直接作为P48优化。P80的合计则减少约1075 μs（66.0%），证明它并非只把同量成本移出kernel计时边界。上表服务值是两个已测区间之和，不把它称为整个Layer或Model latency。

这项对照回答了原因；生产修复应稳定KDA执行线程资源或避免前置BMM破坏team，同时保持投影效率，并评价完整调用链。简单固定到44/64个worker会减少实际使用的核数，不能仍声称P48/P80充分并行。

## 隔离、正确性与保存范围

所有编译、微诊断、功能检查和服务实验均在Docker。沿用physical core及全部SMT兄弟预留、每worker一个逻辑CPU、均衡交错顺序、OMP_PLACES/PROC_BIND/THREAD_LIMIT、宿主用户态排除和其他容器暂停/恢复。两档服务外部userspace overlap最大值均为0；每个记录的KDA调用都验证了P个不同worker TID和正确CPU顺序。全部隔离恢复通过。

三个微进程分别核验插桩Base/FuseRow1的output、conv state、recurrent state与生产版本逐位一致。相同BMM几何的原/guarded输出逐位一致，max abs error为0。真实服务两臂及两档的输出token IDs SHA相同；token核验和独立数学/state核验的范围分开记录。主DECODE没有持久workspace增长或activation pool miss。生产decode源码/二进制SHA与此前扫描一致。

[service_costs.csv](service_costs.csv)和[micro_costs.csv](micro_costs.csv)提供可直接读取的时延数据；[summary.json](summary.json)保留所有分段、微数据摘要和服务配对；[raw_manifest.json](raw_manifest.json)索引三个微进程、两个真实模型进程、全部trace及隔离记录，并含SHA；[diagnostic_build_manifest.json](diagnostic_build_manifest.json)记录生成插桩源码和binary；[final_sanity.json](final_sanity.json)记录生产文件/恢复核查。原B8数据保留，没有用诊断表覆盖论文主表。一个模型加载前的scope配置失败归档，不进入任何性能数据；一次被实验锁拒绝的空目录启动未产生样本，待前次恢复后才执行。

诊断代码在独立分支，默认服务路径关闭。临时生成的cost源码/.so仅在ignored build/，没有覆盖生产native文件；未使用的service64配置已删除。

Docker内复算：
```sh
python /workspace/research/kda_system/bench/diagnose_decode_cost.py \
  --summarize /workspace/research/kda_system/runs/decode_overhead_20261208 \
  --out /workspace/research/kda_system/results/decode_overhead_20261208/summary.json
```
