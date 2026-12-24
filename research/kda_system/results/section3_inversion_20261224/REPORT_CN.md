# Section3：最新 AMX CPU inversion 实测证据

本次只补 Section3 数据，未重跑 Section5 主表/消融/核数扫描或 decode。Docker 内一次同输入回放，零模型加载；P64/interleaved、B1/H32/D128，G/N 均 C64，A/V=C32/W8，V 为 private value pv2。实际64-worker FTZ/DAZ/RNE、单核绑定与全部 SMT 兄弟预留、逐位检查、主计时零增长和环境恢复均通过。

8K 未插桩 G 中位数 **22.431 ms**；旧 serving 主表 G 为 22.483 ms（相差 -0.23%）。这是同输入 recurrence 回放，不能替换 serving layer/model 指标，也不把本轮非直接配对 G/N 绝对中位数之商当作正式加速比。

## 8K 核心拆分

|区间|实测/归因 ms|占插桩完整 kernel|
|---|---:|---:|
|Q L2 norm|0.408|1.82%|
|K L2 norm|0.410|1.83%|
|Stage1 对角 Gram|4.131|18.37%|
|Stage1 非对角 Gram|3.277|14.57%|
|Stage1 matrix inverse（计算税）|0.426|1.89%|
|Stage1 U/Z 重算（计算税）|2.408|10.71%|
|Stage1 Kend 准备|1.124|5.00%|
|Stage2 Scan+Snap|4.810|21.39%|
|Stage3 Out+Reload|5.361|23.85%|
|公共 output.zero|0.122|0.54%|
|入口/mark空区间与余项|0.008|0.03%|
|合计|22.485|100.00%|

- 计算税（inverse+U/Z）：**2.834 ms，12.60%**。
- 有用 Stage1：**9.350 ms**；(有用+计算税)/有用 = **1.303×**。
- Scan+Out：**10.171 ms，45.24%**。
- 上游 gate_stage 的 make_prefix on/off 直接差值中位数为 **0.129 ms**；不计入上述 core。

**计时归因限制**：s4/s5 保留原来的两个 parallel_for，未拆 barrier。worker 用 CLOCK_THREAD_CPUTIME_ID 累计 Gram/inverse、U/Z/Kend 子段，按 CPU time 比例分摊各原 parallel_for 的 wall time，因此这些子段是加权归因，包含按比例分摊的派发/设置/收尾，不能当作独立 barrier 下的反事实 wall time。完整各阶段采用实际“总时延中位数”的那一个诊断样本，确保各项严格相加；三轮所有原始时钟均保留。

**论文需区分 FLOPs 与耗时**：约 2.1–3.1× 的理论运算模型不能直接作为实测时间倍率。本轮 Stage1 时间倍率仅 1.276–1.340×，8K 为 1.303×。代码中额外 U/Z 重算使用 stock BF16 pack/AMX BRGEMM，matrix inverse 是较小的 FP32 16-block 计算；有用准备还包含指数、转换、读写、FP32 对角 dots 与短 Gram 工作。各类运算的单位 FLOP 成本不同，原 parallel_for 还有公共成本。上述是代码与阶段时钟支持的解释，没有测量每个指令类型的硬件吞吐或纯移除额外计算的反事实。本轮也未验证原论文 Eq.(4)–(5) 的 FLOPs 分母定义。inverse+U/Z 的归因时间不能直接等同于 G→N 净节省；N 仍执行 residual solve 等必要计算，并改变状态扫描与输出的数据流。

## 五长度阶段与每 token 代价

|L|原 G ms|计算税 ms / %|Stage1 时间倍率|Scan+Out ms / %|Scan µs/token|Out µs/token|
|---|---:|---:|---:|---:|---:|---:|
|1K|2.826|0.327 / 11.79%|1.276×|1.233 / 44.43%|0.568|0.636|
|4K|10.993|1.304 / 11.93%|1.281×|4.924 / 45.03%|0.590|0.613|
|8K|22.431|2.834 / 12.60%|1.303×|10.171 / 45.24%|0.587|0.654|
|16K|46.404|6.023 / 13.08%|1.315×|20.612 / 44.76%|0.585|0.673|
|32K|94.058|13.053 / 14.04%|1.340×|41.051 / 44.14%|0.583|0.670|

|L|G µs/token|N µs/token|Scan+Out µs/token|
|---|---:|---:|---:|
|1K|2.760|2.073|1.204|
|4K|2.684|2.119|1.202|
|8K|2.738|2.090|1.242|
|16K|2.832|2.104|1.258|
|32K|2.870|2.128|1.253|

当前 Scan 近似线性；Out 从4K的0.613升至8K的0.654、16K的0.673 µs/token，变化温和。**未观察到明显的 L2/L3 阈值跳变**，不能把工作集超过缓存容量直接写成实测 sharp cliff。Scan/Out 同时包含 GEMM、pack、状态更新与全局缓冲访问，45%左右是阶段成本，**不能全部标为纯 state I/O 或 DDR5 memory tax**。

## 实际分配审计

|L|G Work MiB|其中 snap MiB|其中 inv MiB|外部 prefix MiB|
|---|---:|---:|---:|---:|
|1K|74|16|4|16|
|2K|148|32|8|32|
|4K|296|64|16|64|
|8K|592|128|32|128|
|16K|1184|256|64|256|
|32K|2368|512|128|512|

Work 逐张量 constructed/capacity 字节与 initialized_bytes 完全相等。8K：qn/kn/U/Z/Kend/delta各64 MiB，F/inv各32 MiB，diag16 MiB，snap128 MiB，总592 MiB；Work 内 owned_prefix 为0，graph 传入的 prefix 另128 MiB。32K Work为2368 MiB（2.3125 GiB）。

|方案|实际计算 worker|Prepared KiB/worker|Prep KiB/worker|Row KiB/worker|Reference KiB/worker|数据总 KiB/worker|全体数据 MiB|对象额外 B/worker|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|N|32|72.5|112|160|225|569.5|17.7969|432|
|A|32|244|52|96|0|392|12.25|240|
|V|64|244|52|48|0|344|21.5|240|

**需求文档中的旧 A=456、V=376.5 KiB/worker 应更新为当前实际 A=392、V=344。** Prepared 按 sizeof 与实际数组容量，Prep/Row/Reference 按现有 vector capacity 读回；六长度保持恒定。对象开销另列，未用手写理论公式替代运行期分配。这里是每个端点所需 recurrence scratch；同一诊断进程保留其他模板实例不计入该端点，通用输入/输出和 graph 的线性 workspace 也未冒称 O(1)。

宿主缓存 sysfs：每核 L2=2048 KiB，L3=516096 KiB（504 MiB，shared_cpu_list=0–239）；P64 聚合 L2=128 MiB。G Work 在 **2K 已达148 MiB超过聚合 L2**，8K592 MiB超过L3。聚合 L2不是统一可互换的缓存池，容量比较只说明物化负担，不能独立证明 miss 数或 DRAM 流量；N/A/V局部 scratch 均小于单核2 MiB L2。

## PMU 与持续带宽

实际实验容器 perf_event_open 对 CPU LLC 标准事件返回 **EPERM (errno=1)**；宿主 perf_event_paranoid=-1，不能据此说整台宿主没有 PMU 能力。记录12个可见IMC设备，但其events目录没有cas_count_read/write别名，未猜测型号特有 raw 编码。未改生产容器权限，也未声称测得 L2 miss、LLC miss 或 DDR5 MiB/layer。按需求降级保留上述G/N曲线。pmu_memory.csv 在此为降级原始样本，不是硬件计数。

P64 STREAM-style OpenMP Triad，FP64 3×1GiB（总3GiB，远大于LLC），2次预热+10次正式：逻辑持续带宽中位数 **590.88 GB/s**，最高592.58 GB/s，结果正确。采用普通 temporal stores，24字节/元素口径不含RFO；这不是IMC实测DDR5字节。

仅作为条件性大块传输参照：假设8K整个2×592MiB都走DRAM，且达到上述Triad逻辑带宽，时间约 **2.101 ms**。缓存命中/重复访问、访问模式与实际流量未测，因此该数不构成实测 memory tax 或无条件 latency lower bound；不能据此保留论文中未经验证的“至少1.5ms DDR5税”表述。

## FLOPs 核验

使用模型 config SHA256=a6ac3c2c4b5aa72370f9727f49ffa4432715d20061889acdb37c688be853096e，H32/D128/C64，代表decoder layer1（MoE：8个active routed+1个shared expert）。2 FLOPs/MAC，按当前G的矩阵乘和FP32 inverse求解运算逐项计算，不把exp/elementwise/conv纳入常规矩阵FLOPs。

|L|G recurrence GFLOPs|完整层矩阵/求解 TFLOPs|比例|
|---|---:|---:|---:|
|1K|5.447|0.218|2.499418%|
|8K|43.576|1.743|2.499418%|
|32K|174.304|6.974|2.499418%|

8K的2.5%在该明确口径下正确（精确2.4994177%，一位小数2.5%）；分母含QKV/O/beta、forget+norm两级gate投影、router、active MoE和shared expert以及KDA。不把全attention层或整model混入该KDA layer分母。脚本保留独立short-conv FLOPs，不作硬件计数或峰值吞吐论证。

## 插桩、噪声与交付

|L|诊断相对原版中位数偏差|配对偏差中位数|G A/A max|<3%验收|
|---|---:|---:|---:|---:|
|1K|-1.77%|-1.36%|75.89%|通过|
|4K|-0.52%|-0.37%|3.08%|通过|
|8K|+0.24%|-0.39%|1.89%|通过|
|16K|-0.77%|-0.12%|2.96%|通过|
|32K|-1.13%|-1.54%|2.26%|通过|

1K有一次未插桩G尖峰，A/A达75.89%，所有样本保留；该长度只作辅助观察，不把末位比例当精确结论。4K–32K A/A最大3.08%，8K1.89%。诊断版所有长度输出及完整state与原版**按字节逐位一致**；A/V逐位一致，跨算法NRMS≤0.02。

原G生产.so与既有build manifest SHA核对一致，诊断仅位于build/native/section3_diag，所有插桩受编译宏保护，未增加生产path阶段/barrier。隔离helper退出且环境恢复errors/affinity_mismatches均为空。没有额外模型加载、三block、删样本或A/A触发重跑。

源文件：bench/section3_inversion.py、section3_flops.py、export_section3.py及native/build_section3.py、section3_tools.cpp、section3_scratch.inc。完整raw clocks/CPU time权重、直接配对与样本、运行期bytes、浮点/worker审计、SHA、PMU失败及恢复回执均保留。原始环境快照/隔离日志独立归档，未提交大型捕获.pt。

可引用：8K阶段拆分与计算税；O(L) Work对比O(1)局部scratch；统一口径下2.5%理论FLOPs。需修订：理论FLOPs倍率不等于阶段耗时倍率；缓存容量溢出不等于已测DDR5税；A/V scratch旧数字。
