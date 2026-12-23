# llama.cpp KDA 的 FTZ/DAZ 不一致诊断

结论：旧test stack只给G/V的数值worker加了FTZ/DAZ保护，L沿用ambient环境，造成少数KDA层出现次正规数慢路径。代表layer1未出现这种严重情况，所以旧layer收益低估了L在全model中的额外开销。这个公共实现遗漏不能算成AMX设计收益。

仅固定P64/B1/L4096，一次模型加载、5条必要边各3组直接A/C/A，45个正式请求；随后仅回放同请求的首层与代表层输入。全部执行、构建和分析在Docker，未重跑六长度矩阵。

## 直接证据

|KDA ordinal（0-based）|实际model layer index|ambient off中位 ms|FTZ/DAZ on中位 ms|
|---|---:|---:|---:|
|0|0|383.796|43.481|
|1|1|47.002|44.478|
|17|22|126.483|42.925|
|18|24|77.320|43.067|

直接配对的model时延节省中位数为515.576 ms，20次KDA合计节省508.183 ms，其他model区间仅变化7.393 ms。ordinal0/17/18三层贡献KDA节省的90.89%，是旧model/代表layer差异的主因。

## 原recurrence中的次正规值计数

诊断版保留原浮点运算和调度，只在独立ignored源码树内加入整数位分类；其输出/state与未加计数的原实现按相同模式逐元素相等（torch.equal）。带计数的latency不进入任何性能表。

|捕获层|FTZ/DAZ|Q/K/V/g次正规观测|state衰减后次正规观测|update后state|输出|
|---|---|---:|---:|---:|---:|
|0|off|0|2810098|0|0|
|0|on|0|0|0|0|
|1|off|0|0|0|0|
|1|on|0|0|0|0|

首层off有2,810,098次衰减后state元素观测为FP32次正规值：head13占2,810,045次，head10占53次；第2个token起出现。head13的MXCSR从0x1fa0变为0x1fb2，DE与UE状态位置位，佐证该worker消费了次正规数并发生underflow。这些是累计元素观测和sticky状态位，不是独立元素数或硬件assist计数。它发生在state×exp(g)之后、state×k点积之前，后续rank update又恢复正常值。因此只查原始输入、最终state或输出会漏掉。

同输入原kernel回放（无计数，3组直接A/C/A）：

|捕获层|off ms|on ms|直接开关收益|
|---|---:|---:|---:|
|0|382.856|50.009|7.657×|
|1|46.445|45.680|1.017×|

两个捕获层开关前后的最终输出/state也按字节完全一致（另用连续张量uint8视图核验）；诊断计数文件中的bitwise字段是torch.equal数值相等检查，不将它混称为逐字节比较。FTZ把衰减后极小的结果归零，DAZ使次正规操作数按零消费；本次同时切换两位，没有分别测两者贡献，也没有硬件assist计数，不能把上述元素观测称作assist数。

## 统一环境后的公平4K三层结果

|Level|G ms|L ms|V ms|G/V|L/V|
|---|---:|---:|---:|---:|---:|
|kernel|11.538|43.824|4.284|2.693×|10.230×|
|layer|46.188|82.043|39.883|1.155×|2.063×|
|model|1189.456|1888.948|1064.913|1.113×|1.775×|

绝对latency是各端点中位数，V使用两个公平对照内六个正式请求；加速比来自各自的直接(A1+A2)/(2C)，不能直接拿绝对中位数相除。kernel只指layer1 recurrence的C++ body；layer是完整decoder layer1，model是包含20个KDA和7个full-attention层的同步完整forward。

开关对照如下；G0/V0仅表示ambient off，它们recurrence内部的原FTZ保护仍然开启，所以这些边主要检查公共model工作是否因环境变动而改变。

|边|指标|基线 ms|候选 ms|直接收益|最大A/A|
|---|---|---:|---:|---:|---:|
|G0→G1|all_kda_cpp_ms|225.040|224.063|0.998×|1.87%|
|G0→G1|layer1_ms|45.817|46.231|1.001×|1.76%|
|G0→G1|model_forward_ms|1191.147|1189.912|0.998×|0.82%|
|G0→G1|prefill_kernel_ms|11.339|11.419|0.993×|1.25%|
|L0→L1|all_kda_cpp_ms|1365.541|852.316|1.600×|2.97%|
|L0→L1|layer1_ms|83.922|83.005|1.011×|8.10%|
|L0→L1|model_forward_ms|2384.349|1869.791|1.277×|1.88%|
|L0→L1|prefill_kernel_ms|46.315|44.478|1.036×|11.66%|
|V0→V1|all_kda_cpp_ms|85.539|85.779|1.003×|1.13%|
|V0→V1|layer1_ms|39.853|40.128|0.991×|3.57%|
|V0→V1|model_forward_ms|1066.611|1066.017|1.003×|0.89%|
|V0→V1|prefill_kernel_ms|4.319|4.326|0.983×|6.70%|

本次公平L/V对照的kernel/layer最大A/A为15.55%/10.33%，model最大0.73%；全部样本保留，不自动扩测，不把单点的百分比末位当作精确结论。

统一后L各KDA层耗时接近，model收益低于代表layer收益是正常的组成差异：完整model还包含投影、MoE、公共KDA外围以及7个full-attention层，它们在两种计时范围中的占比不同。不能要求layer/model加速比相等，也不能用单层节省乘20代替实际整model测量。

## 公共修复与论文使用范围

native/float_env.cpp在实际OpenMP worker上设置MXCSR FTZ/DAZ；runtime/float_env.py在model计时前设置、计时后审计。所有45个正式请求及预热的64-worker前后都符合所选模式、单核affinity和RNE舍入模式；主计时workspace扩容/pool miss为零。G/L/V同用公共控制，原GGML数学、dtype、调度和既有G/V二进制不变。关闭仅用于明确标记的诊断。

只调用torch.set_flush_denormal(True)不足以证明所有worker一致。20层时钟存固定C++数组，计时结束后读取；环境控制、审计和诊断scan都排除在正式kernel/layer/model时钟之外。公共FTZ/DAZ、workspace、线程环境及输入协议统一属于实现底线，不能作为单方优化贡献。

旧20261223六长度L/G/V表保留历史数值，其L model收益受到FTZ/DAZ不一致污染，不能作为架构设计的最终论文证据。当前只验证了公平4K点；其余五点需要按统一环境重新采样，未在本任务中自动重跑或推算。

所有生成token IDs一致；独立捕获kernel数值检查与token检查分别保存。原/诊断库数值相等、全部workspace/实际绑核、两次隔离清理恢复均通过。上游源码本身没有发现这组x86 FTZ/DAZ设置；此处结论针对我们的移植test stack配置遗漏，不把它描述为llama.cpp算法正确性错误。

结果文件：fair_4k.json、controls.json、per_layer.json、mechanism.json、same_input_replay.json、subnormal_counts.json、functional_workers.json、provenance.json及raw_context.tar.gz。两层捕获payload保留在远端ignored build目录，SHA256/大小和再生成方法在capture_manifest.json；Git中不加入数百MB张量。全部原始请求/trace和代码来源已保存，无删样本。

后续更新：统一FTZ/DAZ的[固定64核完整六长度三层对比](../prefill_llama_uniform_20261223/REPORT_CN.md)已完成，论文主对照使用新表；本报告的诊断/历史数值与原始记录保持原值。
