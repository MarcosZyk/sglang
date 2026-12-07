# AMX KDA：问题、干预与证据台账

本台账记录每个已经发现的问题及修复，不把新候选的退化与原始完整模型0.974795×混为一谈。每项都保留原毫秒、单因素干预、失败启动或反例、代码与数值验证；未部署的实现明确标记。数据目录均位于reports/kda_system，全部程序在Docker中执行。

## 1. 同核竞争：CPU affinity没有保留CPU

原实验只限制benchmark自己的CPU集合，忽视了旧项目服务的scheduler仍固定在CPU8。三次active→pause→restore同worker干预中，64核/32heads/T4096的原baseline从62.6457ms降到11.3676ms，再回到54.9898ms；caller runqueue等待从50.8975ms降至0，再回到42.2871ms。T1和T1024也复现。

修复：性能campaign前记录所有项目服务及实际worker绑定，暂停重叠的备用服务，结束时恢复；固定锁不能替代这个检查。此项是实验环境修复，不记为kernel加速。它证明原实验受到干扰，尚不单独解释完整模型63个配对值的2.59%退化。

证据：[因果干预](../../reports/kda_system/causal_diagnosis_20261109/background_pause_control/REPORT.md)、[原始latency](../../reports/kda_system/causal_diagnosis_20261109/background_pause_control/latency.csv)。

## 2. 继承preload破坏实际线程绑定

一次新增thread profile启动继承LD_PRELOAD，实际检验显示workers全部在CPU8；该启动在采纳计时前被拒绝。清空preload后，worker逐一固定在目标物理核心，进程只加载Torch的libgomp。

修复：Docker exec与每层subprocess env均显式设置LD_PRELOAD为空；在Torch导入前设置affinity，模型加载后再次验证真实worker。失败启动留存。原45次clean model和30个clean kernel进程本来就清空preload并绑定通过，不追溯为这次失败的受害者。

证据：[失败前检验及成功重试](../../reports/kda_system/clean_diagnosis_20261109/READOUT.md)、thread/与thread_retry_ldclean/目录。

## 3. 短调用仍承担完整workspace初始化

旧实现即使走T≤16的SIMD recurrence，也创建约298KiB的完整C32 Scratch，短路径实际只需要Q/K/gate行。控制中保持完整尺寸、仅缓存workspace可直接分离allocation/zero setup与容量效应：32核/default/T1原baseline0.027132ms，cached-full0.020874ms，三进程配对1.217/1.300/1.371×。64核cached-lean约0.030596→0.022963ms。

修复候选：调用路径分别管理workspace，缓存可复用工作区。已通过fresh/continued及ragged/invalid数值控制；未统一启用。T16的lean路径存在退化，说明“更小的工作集”不是自动更快，也不能据此宣称测到了L1/L2 miss。

证据：[workspace逐项对照](../../reports/kda_system/clean_diagnosis_20261109/workspace/REPORT.md)、[原始latency](../../reports/kda_system/clean_diagnosis_20261109/workspace/latency.csv)、clean_workspace.cpp。

## 4. 线程团队规模与有效head任务数不匹配

B1/H32的原parallel_for只有32个有用head任务，64/96核团队无法得到更多head并行。无算术dispatch控制揭示额外成本：64核/default0.02074ms，PASSIVE0.12746ms；96核为0.02986/0.16803ms。保持数据和算术不变的value切分可增加任务，却会重复normalization，因此不同T和等待策略的净效果不同。

修复候选：按序列长度、head任务量和等待策略选择grain/值行切分；不统一指定PASSIVE，不统一增加线程。96核/PASSIVE/T1的serial-lean控制0.241764→0.133517ms，三进程1.944/1.645/2.101×；default策略下serial则明显更慢。空dispatch不是有效KDA输出，其比值不写成贡献。

证据：[线程与有效任务对照](../../reports/kda_system/clean_diagnosis_20261109/READOUT.md)、kernel/与workspace/原始窗口。

## 5. 新empty输出候选触发并发首次触页

原baseline与旧optimized都先zero输出。新增at::empty候选删除了连续初始化，令按head工作的多个worker首次写同一尚未驻留的页。T4096/H32/D128/BF16产生32MiB token-major输出，一页包含约16个head的输出块。64核：zero12.0846ms/8193minor faults；empty140.6964ms/123551faults；按连续页分工先触页11.9503ms/8193faults。32/96核也复现。major faults与caller runqueue基本为0。

修复：不直接把empty作为通用优化；按页分配首次触碰的worker可以逆转放大。9个进程中有一个96核单元页已驻留，所有策略fault为0，放大消失，明确了机制成立的条件。按页触碰只是修复empty候选相对zero的退化，不是相对旧baseline的新加速。

证据：[内存机制与反向干预](../../reports/kda_system/clean_diagnosis_20261109/MEMORY_FINDINGS.md)、output_init/、output_pages/；clean_output_pages.cpp。

## 6. 原接口每次返回新输出，无法利用跨调用的驻留页

新增显式caller-owned out接口，调用者负责消费完成后才归还buffer。算术和state更新相同；所有live输出完整覆盖，invalid输出仍为零。预先分配并触页的输出在steady-state T4096/H32得到：32核11.3591→6.7900ms，64核11.2788→6.9006ms，96核12.3021→7.2905ms；三进程配对中位数1.651/1.618/1.660×，每次minor faults8193→0。

修复候选已在kernel接口完成，尚未集成SGLang buffer生命周期。首次32MiB分配+触页约2.3–2.8ms，必须单独计入冷启动或Tsteady+Tsetup/N的摊销。T1024本来fault为0时只有约2%–5%收益。这项真实kernel机会来自allocator/residency与调用负载，不能代替原0.975×的归因，也不宣称新E2E效果。

证据：[buffer复用及setup数据](../../reports/kda_system/clean_diagnosis_20261109/MEMORY_FINDINGS.md)、output_reuse/；clean_output_reuse.cpp。

## 7. 已排除的快捷解释同样保留

本机L1D48KiB、L2 2MiB，单head FP32 state64KiB。PMU读取EPERM。容量/associativity分析只产生待测假设，不直接等于cache-miss归因；short row16/32/64与消除重复normalize的缓存控制都未稳定胜过原stream128，未部署这些退化候选。incoming gather改block transpose降低的是该阶段聚合worker CPU时间（例如64核/T4096约61.7945→44.7624ms），不能当作完整kernel墙钟，更不能当作完整模型效果。

原KDA core只占clean完整forward约1.8%–3.1%，其余成本需在相同请求中测量。原0.974795×是21case×3process的63个cohort配对median之几何平均，不是多数kernel的比值。matched_negative_20261109已完成36个cohort、72个原workload请求，以及6个观测开销对照和5个warmup请求。保留原负面case的token IDs/output与B1/B2/B4，同进程A/A、A/B、实际batch、KDA/MoE排他分区与原始毫秒。B2/B4/2776→115的配对E2E中位数分别1.00675/0.99918/1.00243×；B1的1.12640×伴随A/A0.62187–1.01028的波动，不能当作KDA收益。24组输出三元比较均严格相同，6个profile开关对照也保持输出一致。

## 8. 完整模型反向干预与共用兼容路径的成本

matched_environment_20261109已完成3轮active→pause→restore，共27个完整模型请求，输入为原2048-token B1，输出缩为2以专门测TTFT。相同baseline_A的prefill forward依次为18.533→4.813→18.052s、17.240→4.707→17.195s、17.587→4.751→17.399s；caller runqueue对应约13–14s→42–43ms→13–14s。source、core和模型不变，服务恢复反向干预重复成立。

第二轮restore出现TTFT约0.976×。相比两个baseline的均值，candidate完整prefill多411.796ms，其中caller CPU多140.344ms、runqueue多264.611ms，余项6.841ms；KDA core却少48.868ms。共享卷积wall多452.198ms，输出norm多186.058ms，同时其他模型阶段抵消一部分差异。此处有直接的逐项耗时证据，不能把412ms错误命名为KDA算术退化；该受控TTFT点也不等于原63项E2E平均值。

暂停后的三个baseline_A中，卷积prefill wall中位数2.152s，minor faults3,442,240，聚合process system CPU58.430s；输出norm0.694s、faults1,114,248、system CPU23.827s。聚合CPU跨所有workers累加，不能当作墙钟。该FP32 convolution和sigmoid-RMS norm是完整CPU模型的共用正确性桥；其allocation、layout和fusion是已用profile定位的后续优化目标，尚未用单因素内存干预建立内部根因，也未实现新修复。投影中只实际观测o_proj；融合QKV/FG投影还在coarse剩余项，未执行的方法不标作零耗时。

证据：[完整模型干预](../../reports/kda_system/matched_environment_20261109/REPORT.md)、phase_resources.csv、forward_delta_attribution.csv及AUDIT.json。全部27次输出hash一致，9次环境交接及服务PID/mask恢复已验证。原128K→512、16K→512、4096→1024的补测在独立matched_long_context_20261109目录完成，保留原始输出预算。9个cohort、1个warmup，3组输出三元比较严格一致，冻结hash和服务PID/mask恢复通过审计。每case仅一轮同模型三元组，不等于全部63项复测。

|原workload|baseline E2E ms（两个A均值）|旧optimized E2E ms|A/B|A/A|
|---|---:|---:|---:|---:|
|131072→512|549426.721|548348.425|1.00197|1.00034|
|16384→512|79704.968|79724.640|0.99975|1.00897|
|4096→1024|72427.025|72527.599|0.99861|0.99524|

128K完整forward约547785.6ms，KDA core6096.75→5739.24ms（−357.51ms，1.062×）；它只占baseline forward约1.11%。16K与4K/O1024的core分别减少14.29/17.36ms，其余共享阶段的delta与A/A变化抵消这点收益。这一补测没有复现原2.52%的E2E负面值；同核竞争的完整模型反向干预已成立，但旧分离campaign没有同期同路径A/A，不能反推出它对每个旧请求的精确影响，更不能把原GM改名为已完全归因的kernel问题。

后续桥接诊断目录bridge_diagnosis_20261109：以实际A3B的packed QKV通道12288、width4 FP32卷积，以及H32/D128 norm公式拆开逐语句耗时、fault、system CPU；先用相同形状/布局的合成值定位，再用完整模型实际输入确认。所有新修复均保留未改路径和同路径A/A，尚不改变旧KDA binary。

## 9. 实际桥接输入、初步逐阶段证据与新启动修复

bridge_diagnosis_20261109/capture已从完整48B-A3B模型的原2048-token请求捕获第一层conv/norm输入。conv输入[12288,2048]的实际stride为[1,12576]（融合QKV/beta/f_a/g_a投影切片），权重FP32 [12288,4]，state stride [36864,3,1]；norm输入[1,2048,32,128]和gate [2048,32,128]均为dense token-major。捕获请求含磁盘快照，latency不作实验结果。

合成值、相同形状/布局的逐语句probe：64核/T2048，FP32 conversion约9.590ms/24577faults，cat19.228ms/24613faults，F.conv1d39.518ms/73767faults，SiLU11.464ms/24577faults，BF16 cast4.903ms/12289faults，result copy7.079ms/12288faults。profiler确认使用aten::mkldnn_convolution，Torch可见新输出100663296bytes；更大的fault总数涉及后端内部工作区等，不把仅有Torch allocation trace直接当作全部分配机制。关闭oneDNN的单次控制由39–40ms变为338.674ms，输出bitwise相同；该冷调用有4次major fault，只作后端路径诊断，不当作稳定backend speedup。norm反复FP32转换/逐元素新输出各约3ms与8193faults；这些为逐阶段诊断时钟，不能把相加结果当作未插桩完整算子。

实际输入上的未插桩原函数A/A、内存阈值、workspace、layout对照正在allocation目录运行。32/48/64/80/96核均衡物理域；单因素改变allocator为进程启动前MALLOC_MMAP_THRESHOLD_=1073741824，未改变host。驻留workspace的分配/触页setup单独计量，BF16输出依然每次新建，不偷偷改变输出所有权；算术/布局变化有独立branch。现已完成30/30进程、5040个variant窗口和全部fresh/continued输出/state bitwise检查，冻结hash及服务PID/mask恢复通过审计。未插桩完整函数结果如下，配对比值是在每个窗口中用两个A路径的均值作为分子，再取进程/窗口统计，故不必严格等于下表两个独立median之商。

|cores|conv T2048 原ms|conv combined ms|配对比值|norm T2048 原ms|norm resident ms|配对比值|
|---|---:|---:|---:|---:|---:|---:|
|32|114.549|72.192|1.637|38.503|2.251|18.124|
|48|105.167|63.881|1.603|37.878|1.544|23.499|
|64|108.182|63.870|1.676|42.047|1.570|27.756|
|80|105.892|63.181|1.665|39.518|1.430|27.641|
|96|104.057|60.962|1.683|41.048|1.305|31.008|

conv faults172112→110669；norm65544→0。64核r0，norm两个A的聚合process system CPU约1574/1611ms，resident为0ms，caller runqueue均为0；conv约3112/3134→1857ms。norm的workspace候选保留两个x转换和全部算术次序，只使FP32输出缓冲区复用且返回新BF16值；因此“norm算法计算本身很慢”被直接对照排除，反复分配/首次触页是这里实际测到的主要成本。这个证据不等于L1/L2 miss归因，也不等于旧KDA core退化。

allocator单因素干预是额外机制控制：T2048 norm38–42ms→10–16ms，并使fault减少，但仍不能消除全部fault；T256卷积却从9–10ms变为约12ms，比值0.750–0.831×。不全局开启该阈值。cached_input在T256还优于tokenmajor combined，布局应按工作量选择。所有反例留在process_medians.csv/windows.csv中。

显式resident workspace首次setup计入单独数据：64核r0，卷积三个诊断buffer总302284800bytes、setup23.803ms；norm302776320bytes、setup31.731ms。模型集成只保留conv所需两个buffer，并按thread/operator限制三种shape；BF16输出每次新建，跨调用存活输出不被覆盖。已通过T1/17/256/2048、形状切换、非零continued state和live-output所有权验证；新模型消融bridge_model_20261109已完成30/30计时请求和8个warmup，所有模式的KDA core保持旧kda_system C32/mode7，分别测试norm-only、conv-only和both。6组完整消融的生成token全部严格一致，冻结hash、模块shape切换/continued/live-output验证及服务PID/mask恢复通过审计。模型首次workspace setup纳入warmup并留日志，不宣称冷启动免费。

|完整模型workload|baseline TTFT ms|both TTFT ms|TTFT配对比值|baseline E2E ms|both E2E ms|E2E配对比值|
|---|---:|---:|---:|---:|---:|---:|
|2048→128|4923.017|3395.551|1.456|12493.885|10955.626|1.148|
|4096→32|11263.140|8156.851|1.379|13105.630|9994.307|1.311|

norm-only的TTFT比值为1.182/1.150，conv-only为1.226/1.163；长输出的E2E改善受相同decode路径占比限制。此处属于共同兼容路径修复的效果，不写成KDA core自身的加速，也不反向重建旧0.975 GM。完整逐请求/排他forward分区/每阶段caller/fault等delta和A/A差异在bridge_model_20261109/requests.csv与contrasts.csv。

## 10. 新候选错误地保留TM布局，进入oneDNN前发生隐式复制

原FP32 conv bridge使用channel-major extended输入。新resident组合候选为了保留token-major而改变extended stride，但F.conv1d会自动contiguous：64核ATen trace显示TM路径在mkldnn_convolution之前新增contiguous→clone→copy_，分配100810752bytes，copy_约9.123ms；CM路径无此复制。两者mkldnn_convolution自身profile约42.636/43.076ms，说明额外成本不是卷积算术。

单因素对照保持缓存input/concat、inplace SiLU、直接BF16输出、weights/state/算术不变，只改extended stride。15进程、5核数×3rep，9窗口，original A/A、CM A/A、TM A/A和fresh/continued bitwise验证通过。32/48/64/80/96核的TM/CM配对中位数1.130/1.143/1.136/1.175/1.184；完整conv原→CM为110.564→62.521、109.699→59.489、107.566→57.738、106.702→54.394、106.387→52.697ms，原/CM配对比值1.751/1.885/1.874/1.948/2.007。新v2模型对照会保留两种layout，只验证这项额外修复；旧KDA binary未改，不能把新TM候选的问题解释为旧0.975的来源。

证据：[布局反向干预与ATen trace](../../reports/kda_system/bridge_diagnosis_20261109/layout/REPORT.md)、windows.csv、paired.csv及AUDIT.json。

## 11. 固定32MiB分配阈值假设没有成立

原norm的FP32矩阵T2048/H32/D128与旧KDA BF16输出T4096/H32/D128恰好都为32MiB，产生了“固定分配阈值”的假设。allocator_cliff做了6个独立进程、glibc2.43 mallinfo2 live/after-free检查，保留递增尺寸的allocator历史。

反例：默认配置单个buffer allocate+zero在预热后，FP32 T2047/T2048/T2049及BF16 T4095/T4096/T4097都可无新direct-mmap块、无fault地复用，约0.04ms。初次16MiB分配确有hblks+1，释放后恢复，说明计数器观测有效。原norm在同一进程中却仍有大规模fault：T2016/2047/2048约12.417/22.485/31.360ms，fault20128/36782/49158，且数据受先前分配/释放历史影响。不能把单个byte-size阈值作为统一根因。

只提高mmap阈值时，单个buffer的direct-mmap增量仍为0，却约3ms/8160faults；这提示已有heap页的释放也可能参与，尚需比较arena在free前后的变化以及固定mmap阈值下的trim单因素干预。该新对照在allocator_trim中完成。此前resident workspace消除fault的真实证据保持有效，但“所有fault一定来自新mmap”被反例否定。

## 12. 已有heap页面回收同样制造重复fault

固定同一个MALLOC_MMAP_THRESHOLD_=1073741824，单因素将MALLOC_TRIM_THRESHOLD_从默认改为1073741824。两arm各3个新进程，64均衡核，保留冷/适应阶段和全部原式算术。

FP32 T2048 allocate+zero：默认trim约3.089ms/8160faults，无新增direct-mmap块；mallinfo2记录arena在分配时增加33554432bytes、free时完整减少33554432bytes。高trim阈值arm中，重复分配无arena增长/收缩，约0.036826ms/0fault。T2047也显示同一机制。原norm T2048在同一单因素对照中27.805→0.796554ms、fault49088→0、聚合process system CPU1077.961→0.031ms；T2016/2047也复现。由此直接定位到heap释放/重新触页，而非卷积或norm算术变了。

这说明allocator不仅可能新mmap，还会收回已有heap；allocation/free的对象生命周期与历史必须纳入模型。部署方案使用显式resident workspace管理特定算子，不全局开启malloc环境调参。6进程、324个allocation观察、126个norm观察及源hash/服务恢复审计完成。

证据：[allocator trim反向对照](../../reports/kda_system/bridge_diagnosis_20261109/allocator_trim/REPORT.md)、allocations.csv、norm.csv和AUDIT.json；[固定门槛反例](../../reports/kda_system/bridge_diagnosis_20261109/allocator_cliff/REPORT.md)。

## 13. 阶段分析器曾将数字mode误读为名称

本轮新增analyze_bridge_model用DECODE字符串判断，但当前ForwardMode的str是'1'/'2'。第一版将decode误分到prefill；请求TTFT/E2E、原profile与输出比较未改动，错误的是后处理阶段标签。已保留phase_parser_v0/作为拒绝的分析。

修复：显式解析EXTEND1/DECODE2，并对每次forward检查extend_seq_lens求和及decode tokens=batch_size；再检查每请求prefill总tokens等于原输入、decode forward次数等于output_tokens−1。v1/v2/v3重新分析，AUDIT写入analysis源码hash与phase_geometry_verified。

正确拆分的v1数据：2048→128和4096→32的prefill完整forward约4913→3385、11255→8150ms；core的逐轮配对差额中位数约0.071/−0.290ms，远小于完整forward减少约1.53/3.09s。改善集中于卷积和norm，不能把它们写成KDA core本身的提速。

## 14. 短norm不需要长tensor的workspace策略

正确阶段拆分后，v1三轮中B1/O128的decode norm约191.616→229.182ms，逐轮配对额外耗时中位数36.436ms，同路径A/A仅约2.619ms。O32对应增加约9.938ms。长tensor的resident方法对短tensor不是自动有利；尚不把这项差额直接归为L1/L2或者某一种Python dispatch，先修复已测到的负面路径。

v3按tensor numel≤4096回到原CPU sigmoid RMS norm，长tensor继续resident，CM卷积、KDA core、dtype、输出所有权等完全不变。与此前fixed-CM两个相同reference路径做3轮同模型单因素对照，原2048→128，共9请求+4warmup。3轮decode norm分别235.022→194.144、238.552→197.450、234.290→194.829ms，配对节省40.878/41.102/39.461ms（1.211/1.208/1.203×），明显超过A/A5.571/1.203/0.351ms；prefill norm在A/A范围内保持不变。E2E比值0.9923/1.0143/1.0068，不能写为稳定新E2E增益。该修复的意义是取消短路径局部退化。

独立T1/17/256/2048、shape切换、continued conv state、存活输出所有权验证，以及9次模型生成token一致性/源hash/geometry/服务恢复审计全部完成。

证据：[短路径单因素修复](../../reports/kda_system/bridge_model_v3_20261109/REPORT.md)、contrasts.csv、AUDIT.json、resident_v3_module_validation.json。

## 15. CM布局额外修复已进入完整模型

v2保留原TM组合与CM组合，同时比较旧pipeline的两个相同A路径，三轮/两个原输入输出预算，24请求+6warmup；norm、KDA core、权重、输出所有权等保持相同，仅conv extended stride不同。所有输出tokens严格一致，源hash/阶段geometry/服务恢复审计通过。

|完整模型workload|原 TTFT ms|CM TTFT ms|原/CM TTFT配对比值|原 E2E ms|CM E2E ms|原/CM E2E配对比值|
|---|---:|---:|---:|---:|---:|---:|
|2048→128|5251.452|3515.675|1.480|12829.670|11130.983|1.153|
|4096→32|10463.909|6936.243|1.509|12309.492|8774.634|1.403|

同进程TM版本对应TTFT约3606.388/7212.294ms、E2E11239.795/9064.452ms。CM比TM的额外收益必须在该同进程对照中判断，不把v1与v2两个server间baseline不同的数值算成layout gain。

证据：[完整模型CM/TM对照](../../reports/kda_system/bridge_model_v2_20261109/REPORT.md)、requests.csv、contrasts.csv及AUDIT.json。

当前发布到研究artifact的实现是opt-in resident_bridge_v3：长tensor驻留workspace、conv CM布局、短norm原路径；正式standby容器未切换实现。原0.974795×仍作为历史观察，原长上下文及负面case的同模型对照、完整模型环境反向干预与本轮共享路径修复各保留自己的因果边界。

证据：[真实输入与内存对照](../../reports/kda_system/bridge_diagnosis_20261109/allocation/REPORT.md)、windows.csv、process_medians.csv、AUDIT.json及resident_module_validation.json。

本次新采集脚本曾两次失败：第一次引用旧request名称错误，发生在模型启动前；第二次在OpenMP verify后未将launcher线程恢复到完整CPU mask，SGLang/libnuma按当前允许集合解析CPU列表时失败并segfault。修复为verify后显式os.sched_setaffinity(0,cpus)再spawn，重试捕获及服务恢复通过。失败目录capture_failed_key/、capture_failed_affinity/和对应服务receipts留存。旧matched_long_context脚本原已包含该恢复步骤，因此此新失败不能反算为原0.975×原因。

## 16. 修复后完整原矩阵验证（2026-11-10，已按新范围中止）

用户要求先确认原0.975x在累计修复后是否仍存在，再依据执行差异定位原因。已冻结full_revalidation_20261110：原21种64核workload、原token IDs/output预算及B1/B2/B4/B8请求组，三次独立重启模型服务。每个case采用legacy baseline A/A、resident_bridge_v3 baseline A/A、resident_bridge_v3 optimized tune7，共315个请求组。环境修复对全部路径相同；未集成的caller-owned输出、精简KDA scratch和调度候选不偷偷启用。

主验证关闭阶段资源profile；实际forward batch、token总数和实际执行core单独轻量记录，并有同路径geometry开关控制。每组输出一致性和prefill/decode token计数自动核验；只有全部63个五路径配对完成才产生全矩阵GM。完成后按预注册规则选最多四个稳定负面case，进行三轮详细阶段墙钟/CPU/runqueue/fault对照。详细profile与主latency分开。

启动检查和第一组五路径请求已通过，当前不能宣称原问题消失。完整结果、实际进度及随后诊断分别位于reports/kda_system/full_revalidation_20261110/{REPORT.md,status.json,analysis.json,diagnosis_contrasts.csv}。程序在Docker执行，暂停自己的两项standby、持有共同pipeline锁，并在退出时恢复原状态。后台入口research/kda_system/run_full_revalidation.sh；local shell id bg_78ec2ec53079。

## 17. 用户调整为ServeGen最小公平对比（2026-11-10）

原315组计划已按用户要求中止，63个已完成请求组和中止中的128K记录保留。该中止属于实验范围调整，不是性能失败。原benchmark server已停止，pipeline锁释放，standby的原PID/cpuset/运行状态恢复。停止时先终止controller，再终止其自有server进程组，避免HTTP线程等待中的长请求阻止退出。

新的公平对比在servegen_minimal_20261110：两种KDA core都采用相同resident_bridge_v3和环境修复；旧未修复baseline退出当前对比。ServeGen85,205个生成sample按全局输入p10/p50/p99和median等长池选择六组：326/1286/6843的B1，1286的B4/B8，以及[326,624,1286,2908]的B4异长。两种B4聚合输入均为5144。源ID/原输入预算保留，固定输出128以隔离输入几何。三次独立model进程、baseline A/A加optimized，共54组/171请求。源码和数据成员在新计时前冻结，不读取旧speedup决定选择。公开ServeGen没有原prompt/image，使用确定性source-ID代理文本，不宣称native图像或原生产payload。

## 18. 批量请求到达顺序使两种core执行不同的prefill计划

首轮ServeGen最小集在异长B4被正确性gate拒绝。四个输入均为[326,624,1286,2908]，总5144，但多线程分别POST不能保证同时入队：optimized执行[1286]及[624,2908,326]两个prefill，baseline执行[326]、[624,2908,564]和[722]三个prefill。source74787的生成token亦不同。因此该首轮异长组不进入公平效果报告，不能将约1.17×解释为KDA收益，也不能在执行计划不同情况下直接归为某个core数值bug。失败源代码、日志、输出和服务恢复保留于servegen_minimal_20261110。

修正为一次/generate HTTP提交嵌套input_ids与rid列表，使用现有SGLang tokenizer manager的_batch_tokenize_and_process→_send_batch_request；预分词批请求在该版本无需新flag，单个BatchTokenizedGenerateReqInput原子派发至scheduler。每请求SSE index映射计时、同一提交时钟、completion事件定义E2E。新分析gate逐forward比对mode/token/batch/sequence lengths/prefix lengths，不仅检查总token数；还保持生成token的严格相同检查。该改动两种core共享，属于实验公平性修复，不作为算法贡献。六组source IDs和长度完全保留，v2源码冻结后重新计时，目录servegen_minimal_v2_20261110。

同时修正controller的SIGTERM处理为先终止其自有server进程组，以解除尚未完成的HTTP请求，随后恢复standby和释放pipeline锁；该修复属于编排可靠性。

## 19. ServeGen最小公平集完整重跑结果

servegen_minimal_v2_20261110已完成54/54主cohorts、171请求、18/18三路径配对，三次独立模型加载。所有配对的实际逐forward计划和生成tokens严格一致；冻结source/binary检查及自有standby PID/cpuset/paused状态恢复审计通过。计时1449.082秒。共同修复对两种core相同。

E2E GM0.983554、TTFT1.001957、TPOT0.975693、prefill core1.045422、decode core0.984706、total core1.017126。当前A3B设定的最大单组prefill core1.130596，未达到1.30。KDA core占完整cohort中位数2.21%；不能将共享norm/conv修复收益算为此次core收益。

1286 B1三轮E2E比值0.695042/0.973739/0.995639。额外E2E3853.463/329.615/37.631ms；A/A8.404/104.660/54.301ms。第一轮TTFT差额−3.186ms、TPOT额外30.367ms/token；core+prepare总差额仅23.679ms，所以主要decode异常在这些计时边界之外。第三轮负面差额小于A/A，没有case通过本轮三次负面均超A/A的筛选。保留所有负面，不宣称已确定原0.975的统一根因或已完全修复回退。证据：COMPARISON.md、M_B1_timing_boundary.csv、latency_contrasts.csv及AUDIT.json。

## 2026-11-10: execution-flow redesign and model-launch validation

This round keeps focused scratch, live-padding, fresh-output ownership and
existing compatibility repairs shared across reference/candidate arms. New
performance claims compare complete core calls, not the previously unfixed
baseline.

- **Mixed-length contiguous assignment:** whole-head jobs have different
  chunk counts but the default contiguous range groups long heads. Instrumented
  ragged longest/shortest callback is about9.13/1.10ms. LPT preserves each
  head's arithmetic and causal order while changing assignment. Three fresh
  processes confirm ragged complete-core gains at all32/48/64/80/96 physical
  cores (GM1.642/1.526/1.328/1.351/1.317x). Equal/B1 controls do not gain;
  the serving policy retains reference there.
- **Windowed preparation is not a free improvement:** exposing independent
  chunk/value-row work adds intermediate traffic and dispatch barriers.
  Removing workspace initialization is useful but several zero-fault controls
  still regress. The v2 candidate remains rejected; no blanket cache-miss
  or paging root cause is claimed.
- **Shared OpenMP team mutation:** an8-worker decode control is fast when
  repeatedly called alone but changes a64-thread model-stage cycle from
  roughly0.34ms to2.6ms. Separate TID lifecycle snapshots show56 workers
  retiring and being recreated. The implemented independent persistent pool
  keeps the model team intact; actual complete-KDA B1/B4/B8 traces preserve
  all64 teamTIDs and CPU/mask mappings.
- **Too many short-task workers:** fixed32 observable marker tasks take
  about38/102/198us to dispatch to pool8/32/64, with profiling disabled.
  B7/B8 do not gain consistently from pool16/32; supported decode policy
  uses8workers for actualB1/2/3,16forB4,reference for other batches.
  This establishes executor-size cost, not the precise mutex/OS-wakeup share.
  Held-out B2/B3 core GMs are1.509/1.333x with bitwise outputs/state.
- **Probe instrumentation storage:** v1 diagnostic Trace records were not
  explicitly cache-line aligned. Unprofiled marker controls never write them,
  so their dispatch-size result is unaffected. Source and binary are preserved
  as executor_probe_v1.cpp/.so; new per-worker Trace usesalignas(64).
  The aligned v2 probe has now been rebuilt and rerun:
  executor_probe_revision.json records aligned_probe_completed=true and
  rebuild_and_probe_pending=false. Fixed32task unprofiled pool8/32/64
  dispatch is38.2/144.2/228.1us; the earlier38/102/198us run remains retained.
  Both establish the worker-count direction, not a fixed KDA overhead or
  mutex/OS-wakeup fraction. Frozen primary kda_flow.so remains unchanged.
- **Model subprocess launch affinity/libnuma:** flow_model_20261110 aborted
  before warmup withSGinit_cpu_threads_env segfault; it contains no accepted
  E2E result. PROC_BIND=true makesTorch import pin master toCPU8; spawned
  children inherit that mask, andlibnuma caches a restricted CPU set.
  numa_parse_cpustring then returnsNULL for the requested64 CPU list;
  installedSGkernel dereferences the result without checkingNULL.
  Restoring caller mask late does not repair the cached parser information.
  Two minimalPROC_BIND=false initializations, entering with64/96 allowedCPUs,
  keep the full mask through plugin import, return a non-NULL parser result,
  and pass exactSG64-worker CPU/mask verification. The new full-model attempt
  uses this shared launch setting forboth arms, explicitOMP_PLACES for pool
  allocation, andSGmanual binding. It does not change host/kernel settings.

Evidence: reports/kda_system/flow_exploration_20261110/{REPORT.md,ANALYSIS.json,
final_plan.json,final_validation.json,executor_profile_v1.json}; initialization
controls: reports/kda_system/flow_launch_diag_20261110/. The failed model attempt
and its restoration receipt remain in reports/kda_system/flow_model_20261110/.


## 2026-11-10: actual chunked-prefill geometry and complete-model reconciliation

The v4 complete-model attempt is now complete:18 main cohorts/45 requests,
six A/A/flow comparisons, one model load and three temporal rounds. It retains
the source-ID-specific proxy text and output32 budget. Generated token IDs and
actual per-forward geometry agree modulo one stable cohort-wide slot
bijection; original64-worker team TIDs and singleton CPU masks survive every
cohort. These are temporal model rounds, not three independent processes.

The standalone ragged input `[326,624,1286,2908]` and its64-core GM1.328
remain valid controlled operator evidence. The actual4096-token serving
budget produces `[326,624,1286,1860]` with zero prefixes, then a reference
`[1048]` append with prefix1860. Applying the full-request91chunk bound
to that first forward would use the wrong workload. Actual first-forward
weights are `[11,20,41,59]`×32. AtP64, static critical load118, LPT70 and
elementary lower bound66. The exact conditional optimum is70: below70 the32
weight59 jobs cannot pair with any job (minimum11), leaving2304chunk work
for32 workers, average72; the feasible32×(59+11),32×(41+20) assignment
attains70. This proves only fixed-cost unsplit-head assignment optimality.

Across20 KDA layers, first-forward paired core ratios are
1.436335/1.354695/1.432547, temporal GM1.407350. Summing both prefill calls
gives1.305652/1.224264/1.191869, GM1.239682; median paired-reference/flow
complete-prefill core is189.059/158.624ms. The unchanged reference tail is
part of that boundary and has its own timing variation. Cold shape-specific
setup is not removed from the first measured occurrence; the first round's
large A/A difference remains in the reconciliation table.

Decode supplies an important counterexample to a universal pool policy.
B1 pool8 has actual-model decode-core GM1.296204. B4 pool16, positive in
controlled operator replay, has actual-model GM0.792051 (per-round
0.817353/0.777852/0.781542) and is rejected as a serving choice for this
measured case. Both retain the model team, so team preservation alone does
not explain executor profitability. The shared gate-preparation clocks also
show small regressions; no cache/mutex/OS-wakeup root cause is assigned
without a matched intervention. B2/B3 remain operator-confirmed rather than
full-model-validated in this two-case run.

TTFT/E2E temporal GMs are1.019343/1.015709 forB1 and
1.018957/1.019186 forraggedB4. These complete-cohort effects are much smaller
than the selected core gain and are not substituted for it. The new execution
policy and its evidence do not establish a retrospective unified cause for
the historical0.974795x matrix. Future changes must compare the actual
append/prefix geometry, retain the reference tail, and report core,
preparation, model-phase and request boundaries separately.

Evidence: reports/kda_system/flow_model_v4_20261110/{REPORT.md,analysis.json,
geometry_r0.jsonl,PREFILL_MODEL_RECONCILIATION.md,slot_relabeling.json,
runtime_checks.jsonl}; standalone confirmation:
reports/kda_system/flow_exploration_20261110/{ANALYSIS.json,final_plan.json};
aligned probe completion: executor_probe_revision.json,executor_profile_v2.json.


## 2026-11-10: caller-owned range0 removes a redundant co-pinned executor role

The dedicated pool preserved the model team but still assigned logical range0
to a second background thread on the caller's physical CPU. Every recorded
caller process has the original64-team caller singleton-bound to CPU8.
Primary/clone-all range0 has a distinct TID on CPU8; caller-clone range0 uses
the original caller TID. Logical width W and all selected CPU/range assignments
remain identical. The candidate creates W−1 background threads and executes
range0 directly while they wake. All W logical completion acknowledgments
remain required. This fixes an execution-role choice that ignored the existing
CPU caller's capacity; it does not identify a measured number of scheduler
switches or one universal cache/C-state cause.

Two isolated clones share one compiled complete decoder. Normalization,
argument checks/output allocation and recurrence are source-equal to the
frozen primary code; BF16 inputs/output and FP32 state retain their arithmetic
order. No precision relaxation, new state format or lower-accuracy path is
used. Wrong-caller eligibility rejects before state-writing publication;
captured callbacks drain before clearing, caller MXCSR is restored even on
exception, and recovery runs succeed. Cancellation remains best effort with
no state rollback. Separate validation passes12 cohorts, continued outputs/
states and live ownership, invalid-slot/duplicate-slot/wrong-caller rejection,
eight exception/lifetime controls and concurrent private calls.

The critical-path model is
`T_all = p + max_i(a_i^all+c_i) + j_all` versus
`T_part = p + max(a_caller+c_0,max_{i≥1}(a_i^part+c_i)) + j_part`.
Arrival, arithmetic and join costs depend on prior idle and adjacent stages;
`T_cycle = T_predecessor+T_executor+T_successor` determines profitability.
Caller computation can overlap remaining worker arrivals and removes the
separate co-pinned range0 thread, but the intervention also changes notification
and blocking order. Source/identity establish that counterfactual, not an
individual synchronization-cost attribution.

The minimal frozen experiment uses B1/W8 and B4/W16, primary A/A plus primary
pool/clone-all/clone-caller,20 state layers, three20-call windows and two
preselected idle conditions0/20ms before real SG-bound64-thread Torch add.
Each fresh process measures1,200 KDA calls and includes12s intentional sleep.
r0 is the pilot; r1/r2 are fresh confirmations. All3,600 timed calls/36
paired windows passed bitwise output/final-state/ownership gates and preserved
the original64 team TIDs/singleton masks. Common per-window reference is the
arithmetic A/A median midpoint, followed by equal-weight window/process GM.

|Case|Fresh reference/caller core GM|Fresh old pool/caller core GM|Fresh clone-all/caller core GM|Fresh reference/caller whole-cycle GM|
|---|---:|---:|---:|---:|
|B1, idle0ms|2.122234|1.197034|1.212813|1.310646|
|B1, idle20ms|1.516900|1.547544|1.730442|1.156142|
|B4, idle0ms|1.385377|1.126223|1.211419|1.182613|
|B4, idle20ms|1.005150|1.348965|1.648722|0.991214|

The ratio direction is baseline/candidate; above1 means candidate faster.
Fresh median-of-window absolute core latencies(reference midpoint/caller)
are0.134879/0.065175,0.171772/0.108463,0.144434/0.103731 and
0.167395/0.171024ms. Those aggregate milliseconds are not divided to derive
the paired GMs. Raw predecessor/core/successor and direct contiguous/whole
cycles are retained; whole cycle excludes artificial idle and is not assembled
from separately aggregated component medians.

Clone-all differs from primary: fresh primary/clone-all core GMs are
0.986990/0.894305/0.929672/0.818188. Keeping this rebuild/runtime-context
control prevents attributing the full primary-to-caller gap to caller role.
Caller/clone-all comparisons use the same compiled decoder.

B1 in both conditions and B4 without delay beat both references in all six
fresh windows. B4 idle20ms beats both in only two of six, with process
reference/caller GMs1.122885 and0.899760 (fresh GM1.005150; all3 GM1.025403).
Its whole-cycle GM0.991214 remains negative. Caller reduces the all-background
penalty here, but this is not a stable reference win or support for a universal
B4 policy. Actual-model transfer remains a separate experiment; historical
0.975x and the rejected v4 B4 pool0.792x boundary remain preserved.

Evidence: reports/kda_system/caller_participation_20261110/{REPORT.md,
analysis.json,caller_r0.json,caller_r1.json,caller_r2.json,validation.json,
build.json,CPU0_HANDOFF_AUDIT.md,CPU0_FRESH_CONFIRMATION_AUDIT.json}.
New analyzerresearch/kda_system/caller_participation/analyze.py ran only on
CPU30, without Torch/benchmark execution. It verifies raw clock additivity,
recomputed window medians, frozen raw/plan/source/library hashes and exact
agreement with the independent core estimator. No measured source, library,
raw result, plan or v6 dependency was modified.


## 2026-11-10: isolated active-placement control is marginal and rejected

The source audit identified ascending actualSG64 workers: B1/H32 activates
domains22/10/0 although allocated cores are22/21/21. A new isolated kernel
permutes the existing ceiling-partitioned64 bins onto the same workers and
activates B1 domains11/11/10. B4 stays22/21/21. It changes no CPU binding,
team width, head/chunk order, packing, FP32 recurrence, scratch or output
semantics. Identity64 and roundrobin64 share one compiled mathematical
callback; identity64 separately controls cloned entry/mapping checks/64
callbacks, and empty bins return before FTZ/scratch.

Build and exact source-reversal/body equality gates pass. Untimed14-cohort
validation checks four continued steps, noncompact Q/K/V, invalid/empty
slots, live output/state ownership, unchanged unused state and duplicate/
malformed-mapping rejection. Original64 TIDs/singleton masks are preserved.
The serialized wrapper restores its own standby PID/cpuset/running/paused
state before releasing the shared pipeline lock.

One fresh process completes720 measured calls/nine paired windows at B1
append1, B1 append1048 and B4 append1-per-request. It uses trained-prefill
activation length proxies and prepared FP32 states, not native decode or
captured continuation operands. Same-library identity/placement core GMs
are1.051647/0.968272/1.041373; KDA+successor GMs are
1.046423/0.964294/1.049878. Identity→placement absolute median core times
are0.142067→0.137636,1.878884→1.897381 and0.137996→0.141478ms.
All ratios are matched-window statistics, not those median quotients.

B1 long prefill loses against identity in3/3 windows. B4 core and B1 decode
adjacent cycles retain mixed directions. The small decode result and
negative long result do not justify a selected-policy change or extra sweep.
Physical-domain placement stays a rejected measured control. It does not
establish a cache/bandwidth/controller cause or explain the separate
caller-role benefit. The cost model retains allocated versus active workers
but recognizes that permutation leaves the ideal equal-bin critical work
unchanged.

Evidence: reports/kda_system/placement64_20261110/{REPORT.md,analysis.json,
source_audit.json,build.json,binding.json,validation.json,placement_r0.json,
placement_r0_plan.json}. The CPU30 analyzer verifies all720 raw clock
identities, window medians, bitwise/ownership gates, source/plan/library
hashes and actual team mapping. Primary/v6 and measured prototype files
are unchanged.

## 2026-11-10: exact-math gate materialization and lifetime control

Current raw BF16 gate preparation casts into FP32, addsdt_bias, multiplies by
exp(A_log), applies sigmoid and scales by−5. Reference creates five full-size
gate tensors. The candidate mutates only the newly cast fresh FP32 storage
for the same ordered arithmetic, retaining all five elementwise passes.
Raw gate/beta inputs remain unchanged, beta activation and CPU metadata are
shared, and every invocation owns a fresh returned gate.

Three independent processes,1,080 unprofiled preparation calls and36 paired
windows pass every output-bit/live-ownership, raw/source hash and original64
TID/mask gate. Inputs are synthetic raw BF16 at actual A3B H32/D128 dimensions.
The direct cycle clocks4MiB Torch-add predecessor, preparation, explicit
result destruction and successor. Preparation versus reference beats both
A/A paths in9/9 windows for every geometry.

|T|Reference→owned prep ms|Matched prep GM|Prep+release GM|Direct cycle GM|
|---:|---|---:|---:|---:|
|4|0.037119→0.033577|1.113996|1.110543|1.027818|
|1286|10.383994→0.953296|10.661388|16.439722|13.423032|
|4096|44.613463→7.224610|6.184140|4.474255|4.379343|
|1048|8.703123→0.981247|8.743525|13.517453|10.970660|

The arithmetic A/A midpoint is computed within each window before
equal-weight window/process GM. Long-gate intermediate lifetime is a
measured avoidable cost, while decodeT4 gives a small prep benefit and mixed
cycle direction. Reference result release atT1286/T1048 is directly about
5.629/4.724ms; candidate is below0.001ms. T4096 candidate final release
still costs about3.584ms. Minor faults fall substantially, but this single
intervention does not decompose cache/DRAM/instruction/allocator-syscall cost
or prove that one-pass fusion is necessary.

The wrapper model includes preparation, core, activated-gate release and
metadata/local-return lifetime. An actual core consumes the activated gate
before destruction; the preparation-only release boundary therefore requires
full-model transfer. V8 transfer is pending and no new model/e2e gain is
claimed here. Existing launch/compatibility/convolution/normalization and
other repairs remain common across arms; the materialization difference is
the explicit tested intervention.

Evidence: reports/kda_system/preparation_materialization_20261110/{REPORT.md,
analysis.json,r0.json,r1.json,r2.json,plan_r0.json,plan_r1.json,plan_r2.json};
research/kda_system/preparation_materialization_worker.py. Named profiler
pilot timings/lifetimes remain separate from these unprofiled controls.


## 2026-11-10: gate branch, producer grain, and actual softplus validation

KDA supports two raw-gate activations. Safe-gate uses
lower_bound*sigmoid(exp(A_log)*(FP32(raw)+bias)); unbounded uses
-exp(A_log)*softplus(FP32(raw)+bias). The earlier five-materialization
controls and one-pass v2/v3 results are valid for the bounded branch.
They use actual A3B H32/D128 dimensions but do not establish the checkpoint's
activation branch. The actual Kimi-Linear48B-A3B checkpoint has no configured
gate_lower_bound; safe_gate defaultsFalse and lower_bound isNone. Runtime
raw gate is BF16[T,4096], and the actual activation is unbounded softplus.

V9's candidate therefore fell back: materialization method was requested
but materialized=False. Four of24 planned main cohorts completed, all four
B1 O32 token outputs equal, with no numerical-diagnostic cohorts and zero
accepted model/materialization gain. The analyzer rejects an unapplied
intervention rather than mislabeling baseline fallback as an optimized
model result. Frozen v9 source, plan and rejected closeout remain intact.
Original strict IPC cleanup rejected a transient unreadablePID and wrapper
exit1 remains recorded; a separate Root-owned same-UID/refcount0 cleanup
retry released two owned objects totalling270557184bytes, restored services
and explicitly released the guard. That retry does not relabel the original
invocation successful.

The new v10 helper supports both branches using owned BF16cast or FP32clone
storage, optional add_, then the branch's activation. Softplus uses
aten.softplus.out into owned storage and literal
torch.mul(-factor,gate,out=gate). It records raw dtype/shape/strides and
actual branch/parameter/ownership metadata; warm attestation must establish
that the materialization intervention applies before main timing.
No frozen v9/runtime/library was edited for this correction.

The bounded one-pass v1 prototype also exposed an exact-numerics issue:
0-z preserved a generated NaN's sign, whereas ATen Vec.neg() flips its sign
bit. All non-NaN values matched, but288 extreme finite-input overflow cases
differed in NaN sign. V1 source/library/failed receipt remain; isolated v2
uses Vec.neg() and passed21 cases/28,446,720 raw FP32 outputs bitwise.
Finite inputs do not guarantee finite intermediates.

V2 then exposed a workload/CPU scheduling issue. Grain1 recruits the original
64-team for T4/H32/D128's16,384 gate elements, while ordinary Torch
elementwise work below32768 stays on caller. Isolated v3 changes only the
grain policy, preserving arithmetic/MXCSR/outputs; source reversal recovers
the full v2 source. Its24-case/28,545,024-element oracle passes, including
T7/T8/T9 threshold cases. Two fresh confirmations accept1,200 calls/24windows.
T4 v3/v2 prep is5.7596x and complete cycle1.4136x. Against strong in-place
Torch, T4 prep is1.2136x but cycle1.0169x with2/6 below-one windows.
T1048/T1286 prep is1.9648x/2.0184x; T4096 is only1.0740x. Above-threshold
v2/v3 differences remain as context/noise observations of the same policy.
These bounded controls are not transferred to A3B softplus.

Actual-softplus control is now verified independently:29 byte-oracle cases,
1,736,704 FP32 outputs, zero mismatches across BF16/FP32 model-flat layouts,
offset/noncompact/channel2/expanded strides, all65,536 BF16 patterns,
signedzeros, NaN payloads/Inf and extreme finite crosses. Applicable BF16
worker results match the frozen v10 helper. Inputs remain unchanged and
simultaneously live outputs own distinct fresh storage. The new worker
retains literal operand order and saves its initial incomplete receipt
before correctness/warmup/timing.

Three fresh actual-softplus processes accept1,080 calls/36paired windows.
Reference creates four full FP32 gates; ownedout retains the four operations
in a single owned output storage. All three prefills beat both A/A references
in9/9 windows. Ratios are reference midpoint/candidate within each window,
followed by equal-weight geometric means; absolute times below are geometric
means of those window medians.

|Append T|Reference prep ms|Ownedout prep ms|Prep GM|Prep+release GM|Direct cycle GM|
|---:|---:|---:|---:|---:|---:|
|4|0.055518|0.056338|0.985436|0.985988|0.986478|
|1048|5.649843|0.991308|5.699383|8.791139|7.191939|
|1286|8.245470|1.071062|7.698407|12.133438|9.895002|
|4096|33.926134|7.075843|4.794642|3.527375|3.452740|

T4 prep is belowone in8/9windows and its cycle in7/9; this is a small negative
storage-only effect, not hidden or pooled away. T4096 minor faults are about
65540/call versus16385/call, matching four versus one64MiB FP32 outputs;
no major faults occur. Counters are counted once perwindow rather than
summing the duplicated per-call window fields. They do not measure the
latency share of first touch, allocator calls, cache misses or bandwidth.

The current interface retains one64MiB gate; it is required by that entry,
not by KDA mathematics. Per-worker/chunk-local gate production is a next
unimplemented boundary. It must preserve the gate producer's FP32 rounding
and MXCSR before the core's existing FTZ scope. No implementation or gain
from that future fusion is claimed. The v10 trained-model result remains
pending; these are branch-correct producer controls with surrounding adds.

Evidence:
reports/kda_system/flow_exploration_20261110/V9_ACTUAL_BRANCH_FAILURE.json;
reports/kda_system/flow_model_v9_20261110/REJECTED_CLOSEOUT_AUDIT.json;
reports/kda_system/fused_gate_20261110/validation.json;
reports/kda_system/fused_gate_v2_20261110/{build.json,validation.json};
reports/kda_system/fused_gate_v3_20261110/{source_audit.json,validation.json,GRAIN_SOURCE_AUDIT.md};
reports/kda_system/preparation_fused_v3_confirm_20261110/{analysis.json,REPORT.md};
reports/kda_system/preparation_softplus_materialization_20261110/{BYTE_ORACLE.json,SOURCE_FREEZE.json,analysis.json,REPORT.md,r0.json,r1.json,r2.json}.
New academic source-only revision:
paper/revision_20261110_flow/{design.tex,INTEGRATION.md}.
