# Decode kernel 冷缓存论文结果

派发修复后，P48/B8 的异常慢点消失；Native 在 P32→48→64 下从 85.02→66.90→51.85 μs 下降。P80 为 53.00 μs，进入整 head 任务粒度的平台区。当前八点支持 CPU-native 相对 GPU-design Base 的 1.129–1.589×收益，不能宣称所有 batch 都有 1.4× 或严格线性扩展。

[verification.json](verification.json) 已通过主表验收，publication_accepted 仅适用于记录协议下的完整 C++ kernel 均值及直接配对收益。4 个孤立尾部尖峰保留，未定位其具体机制，不据此作尾延迟结论。原始数据不删、不改、不选优。

## 主表

固定 64 个物理核：

|Batch|GPU-design Base μs|CPU-native FuseRow1 μs|配对收益|A/A 最大差异|
|--:|--:|--:|--:|--:|
|1|27.322|19.982|1.363×|6.784%|
|2|33.435|21.037|1.589×|0.397%|
|4|48.198|36.695|1.316×|0.835%|
|8|64.219|51.849|1.242×|1.854%|
|16|108.364|92.940|1.166×|0.671%|

固定 B=8：

|物理核数|GPU-design Base μs|CPU-native FuseRow1 μs|配对收益|A/A 最大差异|
|--:|--:|--:|--:|--:|
|32|101.675|85.021|1.196×|0.579%|
|48|76.621|66.903|1.149×|1.035%|
|64|64.219|51.849|1.242×|1.854%|
|80|59.181|52.996|1.129×|1.037%|

P64/B8 两表共享同一组样本。每臂先取一个请求内 63 个实际 DECODE 步的均值；Base 延迟是三组 (A1+A2)/2 的中位数，Native 延迟是三组 C 的中位数。收益独立取三组 (A1+A2)/(2C) 的中位数，因此不要求它精确等于表中两列延迟相除。

图表：[PDF](cpp_kernel_scaling.pdf)、[SVG](cpp_kernel_scaling.svg)、[PNG](cpp_kernel_scaling.png)。误差条为三组配对臂均值的 min–max，不是置信区间。[CSV](kernel_matrix.csv)、[逐对数据](kernel_pairs.csv)、[batch LaTeX](batch64_table.tex)、[core LaTeX](core_b8_table.tex) 可直接复用。

## 公共修复及计时边界

原 oneDNN BF16 gate BMM 会显式选择小于 P 的 OpenMP team，P48/B8 的 OMPT 实测 requested=actual=44，后续 KDA 为48。线程 TID 已复用，team 大小转换仍有入场开销。诊断的 BMM 后空 region 中位数28.678 μs，稳定空 region6.188 μs。

公共 fixed-team AMX projection 保持 P→P，P48 对应6.458/6.814 μs。相同捕获输入中，Base 的 projection+CPP 中位数191.486→127.817 μs，Native172.044→110.467 μs，配对节省中位数分别57.678/57.535 μs。公共修复未将入场成本转移到前置计算。这是 OMPT 微诊断，不是本主表的服务延迟，也不算 Native 的独享设计收益。全部证据见[派发报告](../dispatch_topology_20261208/REPAIR_NOTES_CN.md)。

本表两种设计共用 fixed_projection=true、iomp、hyper barrier、HOT_TEAMS_MODE=1、THREAD_LIMIT=2P、MAX_ACTIVE_LEVELS=1。THREAD_LIMIT 是线程池预留上限，实际活动计算队伍是 P，已用短诊断和正式 warmup 后的实际 CPU masks 验证。生产 decode.cpp 及其 .so 与此前一致；变更的是前置公共投影、拓扑与实验支持。

每一次被计时 KDA 调用都经过 cold_all：active recurrent/conv state、输入、常量、indices 和 caller workspace 逐 cache line flush，并执行完成 fence。flush 在 C++ 时钟外，随后不读 tensor 数据，也不插入空 parallel region。完整 C++ 时钟包含参数检查、short-conv、recurrence、norm、真实 OpenMP fork/join；排除前置 projection、Python/torch.ops/C10 bridge 和显式 cache 准备。

在 A3B 真实服务请求中测量 layer_idx=1 的完整 KDA kernel，每步仅引用该次调用的 C++ 时钟；每步模型的20次 KDA 都记录了时钟并核验 cold_all，不能把“20次已记录”误读为主表取20层均值。首个 EXTEND 不计入 decode。外层 operator/layer/model 时钟包含人为 flush，不作为正常 serving 性能结果引用。

## 任务粒度解释

Base 忠实保留 GPU 的四个 value32 tile/head 和 conv→recurrence→norm 三阶段；Native 每个 task 完成一个 head 的三个阶段，仅一次 parallel region。两者均使用静态均衡任务分配。

|P（B8）|Native 总任务|Native 关键 worker head数|Base recurrence 总任务|Base 关键 worker tile数|Base 等价 head工作量|
|--:|--:|--:|--:|--:|--:|
|32|256|8|1024|32|8|
|48|256|6|1024|22|5.5|
|64|256|4|1024|16|4|
|80|256|4|1024|13|3.25|

这里的任务数描述关键工作负载，不是硬件延迟下界；每任务耗时、固定派发/同步和数据访问共同决定完整延迟，不能只拿 ceil 公式预测绝对 μs。

B2/P64 的高收益符合并行拐点：Native 从32个有实际 head工作的 worker增到64个，但关键 worker仍只有1个head；Base recurrence关键任务数从2个tile增到4个。实测 Native19.982→21.037 μs，没有出现“更大batch反而绝对更快”的反转，Base则27.322→33.435 μs，相对差距扩大。

固定B8的收益曲线是两种任务粒度在核数变化时的阶梯效应，叠加阶段融合节省的固定开销。以下百分比根据上表两列延迟计算；配对收益仍使用原始三组A/C/A统计。

|核数变化|Base延迟变化|Native延迟变化|配对收益变化|
|--|--:|--:|--|
|32→48|下降24.6%|下降21.3%|1.196→1.149×|
|48→64|下降16.2%|下降22.5%|1.149→1.242×|
|64→80|下降7.8%|增加2.2%|1.242→1.129×|

32→48时，两种实现都变快，Base的细粒度任务获得更多并行收益。Native关键worker从8个head降到6个，Base从32个tile降到22个。P48下Native有16个worker各处理6个head、32个各处理5个；Base有16个worker各处理22个tile、32个各处理21个。Native相对Base的关键state元素工作量负担为6/5.5−1=9.1%，因此相对加速比下降。此前P48几乎不提升的绝对延迟异常已经消失。

48→64时，Native关键任务从6个head降到4个，Base从22个tile降到16个；两者都恢复无余数分配，Native消除了较大的整head余数负担。实测Native下降22.5%，Base下降16.2%，配对收益回升到1.242×。这里的等价head工作量只比较state元素数量，不假定两种实现每单位工作耗时相同，也不能把9.1%直接当成完整kernel延迟损失。

64→80时，Native仍有16个worker各处理4个head、64个各处理3个；额外16核分担了非关键worker任务，未把最长worker缩到3个head。Base则有64个worker各处理13个tile、16个各处理12个，关键tile数从16降到13，仍可继续降低延迟。P80的Native粗粒度负担相对Base为4/3.25−1=23.1%。因此Native的+2.2%平台及收益下降与这一结构相容。固定队伍短诊断的空region也仍有P相关成本；没有把微诊断分项严格扣到服务主表，或将这1.15 μs归因于未测的频率、带宽、缓存或前组干扰。

32和64都能整除256个head任务，64的优势不是写死64或独有的整除性质。P32每worker处理8个head，P64处理4个；计算段缩短后，Base三阶段相对Native一阶段的额外派发/同步在总延迟中更显眼，阶段融合的相对收益可更高。这一解释符合实现与总时钟，但本轮未单独量出固定同步节省对32/64差异的精确贡献。当前只支持B8下64是均衡且收益较高的点，不宣称64是所有batch的最优核数；B改变时任务余数和并行拐点也会改变。

B16的绝对配对节省15.424 μs仍高于B8的12.532 μs，而总延迟增长明显，相对收益被稀释。这与固定阶段融合成本在大工作量中占比下降一致。本轮没有用旧热回放的分项时间来拆新冷缓存主表。

## 环境与逐样本核验

物理组按用户提供的0–39/40–79/80–119，OS仍显示一个NUMA node。P32使用最后一组32核；P48/P64在后两组分别24/24和32/32；P80加前组16核。后两组worker编号交错，前组排最后，B8/P80实际head工作量为前/中/后组48/104/104，较重的4-head worker在后两组。所有选中物理核的SMT兄弟一并预留，计算worker单逻辑核绑定；client/monitor/helper使用独立support核。

四组有效运行各一次模型加载，共104个记录请求，其中72个main请求、4536个主表DECODE步骤、24组直接配对。没有三加载、多block或A/A自动重跑。P48第一次启动因monitor旧CPU119不在新cpuset而停止，零warmup/main样本，恢复通过；修复后只补P48。全部配置恢复complete，无错误或affinity mismatch；外部可运行userspace重叠为零。审计中允许的kernel线程清单不等于它们实际抢核，不据此编造干扰结论。

Base数学审计已有20项独立密集参考检查；Base/Native输出及conv/recurrent state逐位一致。公共projection两seed×五batch共10项与Torch oneDNN逐位一致。每个真实batch的20个gate模块在main前均逐位核验；main持久workspace、activation pool、weight packing及输出buffer增长全零。证据在[数值检查](../dispatch_topology_20261208/projection_numerical.json)、[baseline审计](../decode_cold_audit_20261208/REPORT_CN.md)和每P provenance。

[逐步分布](sample_distribution.csv)中有4个超过各组中位数两倍的孤立尖峰：P64/B1 Base2个、Native1个，P64/B8 Base1个，占4536个main步骤的0.088%。相邻步骤立即恢复，没有持续慢段、扩容或已知绑核失效。论文主表全部保留。仅作敏感性分析，将这些点上限设为该组中位数的两倍、重算请求均值和原配对统计，最终收益最大相对变化0.094%，B2峰值和core趋势不变，详见[tail_audit.json](tail_audit.json)。生产采样未启用每worker/硬件计数器，不能定位这些孤立尾部的具体原因；这不支持“零系统噪声”或所有尾延迟均已解释的宣称。

## 来源、复现与使用限制

每P目录保存kernel JSON/CSV、pairs、provenance和raw_manifest，原始tar及全部隔离快照留在AMX：
research/kda_system/results/decode_cold_topology_20261208/p{32,48,64,80}/raw_pP.tar.gz。
P48有效原运行目录是p48_retry。raw_manifest记录大小/SHA，恢复记录的SHA也在verification.json。派发诊断的18次运行、失败P48启动、源码和配置另打包17 MB于dispatch_topology_20261208/raw_dispatch.tar.gz，不把近1 GB未压缩隔离快照拷到Git工作树。

在同一个Docker挂载中，对已保存runs执行 audit.py，再执行 summarize.py 即可重建检查、表格和图；不重新加载模型。图表使用Python3.12和Matplotlib3.10.8，独立依赖目录build/plot_deps，不修改服务venv：
```sh
/opt/.venv/bin/python /workspace/research/kda_system/results/decode_cold_topology_20261208/audit.py
PYTHONPATH=/workspace/research/kda_system/build/plot_deps /opt/.venv/bin/python /workspace/research/kda_system/results/decode_cold_topology_20261208/summarize.py
```
如需安装绘图依赖，在Docker中使用uv pip install --python /opt/.venv/bin/python --target /workspace/research/kda_system/build/plot_deps matplotlib==3.10.8。首次采样配置和运行命令见config_p*.json及每P provenance。

这组数据替代旧decode_cpp_sweeps和core-scaling表作为当前冷缓存kernel主表；旧数据保持原值和原缓存标签，不能混拼。核数比较跨独立模型进程，不宣称多加载置信区间。没有GPU硬件实测、layer/model收益或硬件FLOPS/带宽latency bound。
