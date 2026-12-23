# 固定64物理核：llama.cpp / G / V 三层 prefill 比较

> 2026-12-23 review 修正：本表保留历史数值。后续[FTZ/DAZ 诊断](../prefill_float_env_20261223/REPORT_CN.md)确认 G/V 已有 worker 内保护，旧 L 沿用未开启环境，少数 KDA 层的临时次正规值显著放大了 model 时延。统一环境后的 4K L/V model 收益为约 1.775×，原表为 2.234×。因此本表的 L/G/V 架构收益和对应论文图应待同策略采样后替换，尤其不能把旧 L model 增益全部归因于 AMX 设计；其余五个长度没有重测或推算。原始数据与移植验证保持原值，数值相等不证明浮点环境公平。

实验已完成。Kimi-Linear-48B-A3B-Instruct，B1/H32/D128，1K–32K；一次模型加载，各长度 G/V、L/V 各3组直接A/C/A，108个正式请求、36个预热请求。所有构建、验证、采样和分析均在Docker。

L为固定b13598原始GGML CPU KDA，G为GPU flow baseline，V为AMX native方案。公共SGLang模型栈只替换KDA；layer/model不能标作完整llama.cpp推理引擎成绩。三项设计原因见[LLAMA_KDA_DESIGN_CN.md](../../LLAMA_KDA_DESIGN_CN.md)。

## 三层结果

绝对latency是中位数：G/L取各配对基线平均值的中位数，V取同长度六个正式V请求的中位数。加速比取每个直接A/C/A的(A1+A2)/(2C)后取中位数，不能从本表绝对中位数相除重算。main.csv另外列出G/V与L/V各自的V中位数。

### kernel（毫秒）

|长度|G|llama.cpp KDA (L)|V|G/V|L/V|
|---|---:|---:|---:|---:|---:|
|1K|3.294|11.249|1.374|2.347×|8.364×|
|2K|5.680|21.010|2.171|2.626×|9.560×|
|4K|11.041|45.112|4.266|2.608×|10.640×|
|8K|22.729|93.595|8.072|2.818×|11.306×|
|16K|45.750|189.314|15.808|2.803×|11.934×|
|32K|92.651|386.162|34.158|2.716×|11.203×|

### layer（毫秒）

|长度|G|llama.cpp KDA (L)|V|G/V|L/V|
|---|---:|---:|---:|---:|---:|
|1K|17.253|26.759|15.274|1.131×|1.767×|
|2K|27.531|44.535|24.323|1.125×|1.844×|
|4K|45.471|83.269|40.163|1.141×|2.077×|
|8K|84.274|157.611|70.371|1.194×|2.214×|
|16K|158.371|305.108|128.513|1.221×|2.397×|
|32K|309.609|602.254|248.335|1.245×|2.433×|

### model（秒）

|长度|G|llama.cpp KDA (L)|V|G/V|L/V|
|---|---:|---:|---:|---:|---:|
|1K|0.429|0.712|0.389|1.097×|1.834×|
|2K|0.688|1.266|0.625|1.101×|2.025×|
|4K|1.188|2.372|1.065|1.115×|2.234×|
|8K|2.353|4.583|2.098|1.120×|2.183×|
|16K|5.063|9.745|4.515|1.121×|2.157×|
|32K|12.420|21.655|11.240|1.106×|1.926×|

kernel边界：layer1 recurrence core的C++ body，含QK normalization、公共BF16接口所需的dtype转换、原recurrence、输出与state写回；排除conv、gate/beta、gated norm与投影。Layer为完整decoder layer1；model为完整同步model.forward，含20次KDA。不把这些结果标成裸GATED_DELTA_NET指令吞吐或客户端TTFT。

## 移植正确性与原实现性能一致性

完整未修改GGML源码归档及MIT许可证已纳入native/vendor/ggml；未重写数学或改变原head任务拆分、token循环、SIMD、graph barrier或dtype。新适配器修复了CPY state目标view随slot/layer切换时的指针重绑定，并按输入形状共享持久workspace；原适配器来自ee20d3e63c的已验证二进制，保留原目录。

六长度同输入的输出及最终state与原适配器全部逐位一致；随机65 token、非零state、不同storage、非零slot与续算独立FP32检查通过，未选中slot不变；六长度V/原实现NRMS不超过0.02，完整operator检查通过。全部真实请求的生成token IDs一致。这些检查分别证明kernel数值、绑定与生成token的一致性，不能用token相同代替数值检查。

性能验原/移植使用同一份原GGML共享库、相同输入/绑核/缓存准备及C++ body边界，reserve/Python/C10排除；每长度3组直接A/C/A。配对latency变化如下（正值表示移植慢）：

|长度|原适配器 ms|移植 ms|配对latency变化|原A/A最大|
|---|---:|---:|---:|---:|
|1K|10.710|11.341|+2.48%|5.89%|
|2K|22.809|22.736|-1.11%|4.13%|
|4K|44.471|44.068|+0.93%|11.87%|
|8K|95.028|97.232|+3.47%|5.74%|
|16K|190.000|187.784|+0.78%|5.52%|
|32K|379.139|382.696|-0.23%|1.90%|

最大绝对配对latency差3.47%，六点均通过预定10%的移植一致性验收。4K原A/A最大11.87%，如实保留，未删样本或触发额外实验。此验收比较相同BF16接口下的原GGML路径；原生llama.cpp模型中部分激活可以原本就是FP32，接口转换成本不能全部归因于recurrence或AMX。

## 收益如何传递到model

component_shares.json使用同一请求内20次KDA C++时钟之和除以该请求model.forward；不是把代表层比例推广到全模型。

|长度|G中KDA占model|L中KDA占model|V中KDA占model|
|---|---:|---:|---:|
|1K|15.27%|46.03%|6.93%|
|2K|16.55%|51.42%|7.09%|
|4K|18.76%|57.03%|8.01%|
|8K|18.82%|57.04%|7.79%|
|16K|17.98%|56.90%|7.36%|
|32K|14.86%|51.11%|6.18%|

G中KDA仅约15–19%的model时间，V进一步降至约6–8%；因此G/V kernel的2.35–2.82×收益在model上只有约1.10–1.12×。L中KDA占约46–57%，替换后带来1.83–2.23× model收益。剩余部分包含投影、公共KDA外围、MoE、其他attention层及正常执行开销；未分别测其归因，不能给出三项设计局限各自的收益占比。

## 一致性、波动与环境

两条对照内V中位数差异最大：kernel2.95%、layer1.61%、model0.56%。与上一轮相同P64/B1自然serving三层G/V结果的独立进程比较，全部绝对latency最大变化5.02%（32K V kernel更快）；historical_consistency.json保留18项对照。

正式配对baseline A/A最大：G kernel4.67%、L kernel9.43%；全部layer不超过6.25%，model不超过1.43%。32K V kernel六个单次值为31.13–36.61 ms，范围较宽，完整保留于raw_samples.jsonl/main.json。曲线不是无噪声的确定性测量，三对统计不能证明更细的百分比差异；不默认追加重复。

主采样workspace扩容及activation pool miss均为零。后两个物理40核组各32计算核，worker交错编号，计算核的全部SMT兄弟预留；原GGML recurrence在B1/H32下仍只有32个head任务，外围norm/cast可使用64核，这个上限保留为原baseline的设计。实际worker单核affinity与环境检查通过；本组服务已退出，IPC清理、隔离恢复均通过，无affinity mismatch。

## 结果与复现

- main.json/main.csv：三层latency、两条直接加速比、A/A和V范围。
- paired.json/raw_samples.jsonl：全部正式配对和预热请求，无删样本。
- transplant_validation.json/functional_workers.json：移植与完整operator/worker验收。
- component_shares.json/consistency.json/historical_consistency.json：同请求占比与一致性。
- provenance.json/raw_manifest.json/raw_context.tar.gz：模型、镜像、源码、二进制、输入、原始trace、清理与恢复。
- three_level_latency.pdf/svg/png：可用于论文的三层图。

运行配置见config_p64.json，实施范围见PLAN_CN.md；host orchestration为bench/run_isolated.sh，计算/验证在Docker。导出图表复用build/plot_deps中的matplotlib，设置PYTHONPATH=/workspace/research/kda_system/build/plot_deps及MPLCONFIGDIR=/workspace/research/kda_system/build/plot_cache/config。

代码commit 5997fb843e；G/V既有二进制未覆盖。原GGML源码版本、source/binary SHA256和原适配器SHA256全部随结果保存。

后续更新：统一FTZ/DAZ的[固定64核完整六长度三层对比](../prefill_llama_uniform_20261223/REPORT_CN.md)已完成，论文主对照使用新表；本报告的诊断/历史数值与原始记录保持原值。
