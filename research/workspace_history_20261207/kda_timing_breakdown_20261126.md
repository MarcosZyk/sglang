# KDA kernel、decoder layer 与 serving 耗时拆解

本报告复用 2026-11-26 的 Kimi-K3 layer0 和 Kimi-Linear-48B-A3B serving 主实验；只对原有 M_B1 与 M_B8_equal 做了独立的模块级诊断。主结果来自无阶段 profile 的三次独立进程配对；诊断时钟有插桩开销，不替代主结果。

## 1. Kimi-K3 完整 decoder layer0

|负载|基线完整层 ms|prepare ms|KDA core ms（占层）|finish ms|AMX core ms|仅 core 变化预测层收益|实测层收益|
|---|---:|---:|---:|---:|---:|---:|---:|
|chat_square|156.4|20.6|4.636（3.0%）|130.2|1.353|1.021×|1.035×|
|large_observation|882.2|323.1|12.466（1.4%）|548.0|4.621|1.009×|1.011×|
|ragged_batch|353.8|121.4|11.498（3.2%）|220.2|3.392|1.023×|1.024×|
|replayed_decode_b4|31.4|15.5|0.399（1.3%）|16.0|0.354|1.001×|1.002×|

prepare 包含输入 norm、Q/K/V 与门控投影和短卷积；finish 包含 KDA 输出门控/投影、残差及 dense MLP。表内各阶段取各自中位数，因此与完整层中位数可能有轻微不相等。KDA core 只占基线层 1%–3%；即使 core 完全免费，完整层的理论上限也只有约 1.01–1.03×。

## 2. A3B serving 主实验：whole-cohort 口径

|负载|基线 cohort ms|基线 KDA core ms（占比）|AMX KDA core ms|仅 core 变化预测 cohort 收益|实测 cohort 收益|实测请求 E2E 收益|
|---|---:|---:|---:|---:|---:|---:|
|S_B1|6,939.0|172.4（2.5%）|150.4|1.003×|1.004×|1.004×|
|M_B1|12,243.4|241.6（2.0%）|187.0|1.005×|1.012×|1.012×|
|L_B1|19,220.1|592.0（3.1%）|379.1|1.012×|1.020×|1.020×|
|M_B4_equal|20,232.8|669.8（3.3%）|345.9|1.015×|1.036×|1.036×|
|M_B8_equal|46,731.0|1,259.2（2.7%）|692.2|1.013×|1.084×|1.110×|
|M_B4_ragged|20,331.5|688.6（3.4%）|382.3|1.015×|0.986×|0.986×|

cohort ms 是从一组请求一起提交到最后一条完成的墙钟时间，KDA core ms 是这段期间所有实际 forward 的 KDA core 累计。B8 的“请求 E2E”先取组内请求中位数，约 34.2 s；同组完成墙钟中位数约 46.7 s。计算 core 占比必须使用 cohort 墙钟。预测值按每个进程的 baseline A/B 均值与 AMX 配对后取几何平均。

六种负载的基线 core 占比为 2.0%–3.4%。所有 18 组配对的 prefill core 几何平均为 2.106×，decode core 为 1.137×，两阶段累计 core 为 1.547×；每条请求生成 128 token，decode 会稀释 prefill 的约 2×收益。

按 18 组实际 core 节省量，若其余耗时固定，cohort 几何平均只应达到 1.010×；即使全部 KDA core 零耗时，上限约 1.030×。实测 cohort 为 1.023×，请求 E2E 为 1.027×。

仅 core 变化的预测大多低于 2%。B8 的 cohort 实测 1.084×，而删除全部 KDA core 的上限约 1.028×；请求 E2E 为 1.110×，三进程比值 0.999/1.188/1.152。超出 core 上限的部分不能直接归给 core。M_B4_ragged 的 cohort 配对几何平均甚至略慢于 baseline，说明非 core 的时延变化足以盖过几百毫秒的 core 节省。最终 AMX 与 baseline 的输出序列仅 24/57 条完全一致，输出路径及 MoE 路由可能变化；主实验没有直接记录专家选择，不能据此断言具体路由是 B8 收益来源。

### A3B 的 layer1（第一个 KDA/MoE layer）prefill

|负载|基线 layer1 ms|layer1 内基线 KDA core ms（占比）|AMX core ms|仅 core 变化预测 layer1 收益|实测 layer1 收益|
|---|---:|---:|---:|---:|---:|
|S_B1|12.8|1.32（10.4%）|0.80|1.042×|1.019×|
|M_B1|78.1|4.85（6.2%）|2.53|1.024×|0.956×|
|L_B1|518.3|20.82（4.0%）|12.00|1.022×|0.980×|
|M_B4_equal|439.3|20.13（4.6%）|8.10|1.028×|0.994×|
|M_B8_equal|956.9|38.00（4.0%）|19.57|1.021×|1.077×|
|M_B4_ragged|420.1|19.23（4.6%）|6.93|1.033×|1.011×|

layer1 的子毫秒到数十毫秒 core 节省经常被该层其余算子和跨进程波动盖住；六负载的 prefill layer1 若仅 core 变化预计 1.029×，实测配对 GM 为 1.006×。layer1 时钟是 serving 内实际 forward 的累计，不等于独立的 K3 dense layer0。

## 3. 单独的模块级 profile（仅诊断）

以下时钟都在开启阶段插桩的独立进程内采集。fixed_A/fixed_B 是同一 baseline 实现的前后复测，fixed_optimized 是 AMX；逐行列出以显示诊断漂移。每行六列按调用栈相减形成不重叠的分量，合计为左侧 cohort 墙钟。'服务/其他' 包含调度、采样、HTTP/streaming 与模型调用间隙；'模型非 decoder' 包含 embedding、final norm、LM head 等；'decoder 其他' 包含非 KDA attention、残差、norm 及未单列算子；'KDA 非 core' 包含投影、卷积、参数准备、门控和输出处理。

|负载|实现|cohort ms|服务/其他 ms|模型非 decoder ms|decoder 其他 ms|MoE ms|KDA 非 core ms|KDA core ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|M_B1|fixed_A|14,096.8|351.8|416.7|5,252.9|3,213.3|4,585.8|276.3|
|M_B1|fixed_optimized|13,695.6|364.7|417.0|5,154.5|3,175.1|4,384.5|199.8|
|M_B1|fixed_B|14,252.6|348.3|432.5|5,236.4|3,268.0|4,702.9|264.6|
|M_B8_equal|fixed_A|39,695.2|452.0|438.9|8,590.4|9,423.2|19,593.0|1,197.8|
|M_B8_equal|fixed_optimized|33,570.6|435.4|399.9|4,210.0|8,882.1|18,984.0|659.2|
|M_B8_equal|fixed_B|32,975.9|410.9|402.9|3,877.8|8,895.2|18,332.3|1,056.9|

### KDA attention 内部（同一诊断进程）

|负载|实现|KDA attention ms|短卷积 ms|core 前参数准备 ms|输出 RMS gate ms|已计时输出投影 ms|其余 attention ms|KDA core ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|M_B1|fixed_A|4,862.1|1,863.9|406.3|274.2|283.2|1,758.2|276.3|
|M_B1|fixed_optimized|4,584.3|1,750.7|403.7|228.3|282.1|1,719.6|199.8|
|M_B1|fixed_B|4,967.5|1,824.7|420.8|227.8|289.9|1,939.7|264.6|
|M_B8_equal|fixed_A|20,790.7|11,287.7|2,145.7|1,008.8|419.5|4,731.2|1,197.8|
|M_B8_equal|fixed_optimized|19,643.2|10,845.0|2,147.3|946.6|405.9|4,639.2|659.2|
|M_B8_equal|fixed_B|19,389.2|10,271.5|2,125.3|900.5|392.3|4,642.7|1,056.9|

其余 attention 包含当前插桩未单列的 fused QKV/FG 投影、张量变形及其他调用开销；已计时输出投影在当前模型路径上是 o_proj。子项按嵌套调用相减，和总 KDA attention 相等。

### MoE 内部（同一诊断进程）

|负载|实现|MoE ms|routed experts ms|shared experts ms|router ms|top-k ms|其余 MoE ms|
|---|---|---:|---:|---:|---:|---:|---:|
|M_B1|fixed_A|3,213.3|2,052.8|456.0|112.6|176.5|415.3|
|M_B1|fixed_optimized|3,175.1|2,030.2|448.9|110.5|176.3|409.2|
|M_B1|fixed_B|3,268.0|2,080.4|468.7|114.4|181.7|422.9|
|M_B8_equal|fixed_A|9,423.2|7,901.4|608.7|129.5|224.4|559.3|
|M_B8_equal|fixed_optimized|8,882.1|7,446.8|578.9|125.4|212.0|518.9|
|M_B8_equal|fixed_B|8,895.2|7,464.4|575.3|124.7|212.2|518.5|

### profile 内的 prefill / decode 拆分

|负载|实现|阶段|model forward ms|MoE ms|KDA attention ms|其中 KDA core ms|
|---|---|---|---:|---:|---:|---:|
|M_B1|fixed_A|prefill|2,466.6|660.4|1,546.7|112.3|
|M_B1|fixed_A|decode|11,278.4|2,552.9|3,315.4|164.0|
|M_B1|fixed_optimized|prefill|2,196.6|651.9|1,343.5|59.9|
|M_B1|fixed_optimized|decode|11,134.3|2,523.2|3,240.8|139.9|
|M_B1|fixed_B|prefill|2,499.8|674.0|1,629.0|105.2|
|M_B1|fixed_B|decode|11,404.6|2,594.0|3,338.5|159.4|
|M_B8_equal|fixed_A|prefill|22,823.4|4,322.8|16,004.8|841.3|
|M_B8_equal|fixed_A|decode|16,419.8|5,100.4|4,785.9|356.4|
|M_B8_equal|fixed_optimized|prefill|21,851.8|4,076.6|15,186.0|407.3|
|M_B8_equal|fixed_optimized|decode|11,283.5|4,805.5|4,457.2|251.9|
|M_B8_equal|fixed_B|prefill|21,216.1|4,080.4|14,874.7|726.4|
|M_B8_equal|fixed_B|decode|11,348.9|4,814.8|4,514.5|330.4|

profile 的模块时钟可用于定位占比，不能与无插桩的主实验绝对时延或收益直接拼接；SGLang 的采样和调度部分在模型 forward 之外，未进一步细分。baseline A/B 的 profile cohort 相对差异分别为 M_B1 1.1%, M_B8_equal 18.5%。B8 首次 baseline 与复测相差很大，profile 的候选/基线绝对差不作收益归因；这组数据仅定位时间分布。该独立诊断只有一次模型加载，不构成新的 serving 性能复验。

诊断环境：Docker 镜像 sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503；SGLang 0.5.22；A3B 模型 revision e1df551a447157d4658b573f9a695d57658590e9；64 个物理核各一个 worker。完整启动命令、环境、源码文件 SHA256 和验证结果在 breakdown.json。

原始数据及审计：a3b_e2e_v2/analysis.json、a3b_e2e_v2/cohorts.jsonl、a3b_e2e_v2/geometry_r*.jsonl、kernel_layer_summary.json；本诊断原始记录在 timing_breakdown_20261126/profile_diag_v1。逐配对计算见 breakdown.json，profile 六分量见 profile_breakdown.csv。
