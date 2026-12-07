# KDA 七指标收益基线表

数据来自已审计的 A3B serving 54 个 cohort / 18 个三臂配对 / 3 次独立模型加载；本文件只重新组织已有时钟，没有启动新性能实验。两臂共享模型、CPU 桥接和环境修复，仅 KDA core 版本不同。

## 固定指标顺序与口径

|顺序|指标|计时边界|
|---:|---|---|
|1|prefill-kernel|实际 prefill forward 中，选定的 A3B decoder layer1 的 KDA core 累计。|
|2|prefill-KDA-layer|同一 layer1 的完整 inclusive prefill forward 累计，含 KDA attention、MoE 等。|
|3|e2e-prefill|cohort 内按请求 E2E 排序取中位请求，从提交到其首 token 的时间；偶数 batch 取中间两条的均值。|
|4|decode-kernel|实际 decode forward 中，同一 layer1 的 KDA core 累计。|
|5|decode-KDA-layer|同一 layer1 的完整 inclusive decode forward 累计。|
|6|e2e-decode|同一中位 E2E 请求从首 token 到完成的时间。|
|7|e2e-total|该 cohort 请求 E2E 中位数；每个原始 cohort 内等于 e2e-prefill + e2e-decode。|

e2e-prefill 含请求提交、调度、模型 prefill 与首 token 返回；e2e-decode 含后续模型 forward、采样和传输。它们是服务端到端的事件区间，不等于纯算子时间。B>1 时 kernel/layer 是批次累计时钟，E2E 是请求中位时延；跨边界做 Amdahl 归因需使用另存的 cohort 墙钟和所有 KDA core 累计。独立取跨进程中位数后，两阶段展示值可能不再严格相加。

## 18 个配对的七指标几何平均收益

|指标|baseline / AMX|
|---|---:|
|prefill-kernel|2.0693×|
|prefill-KDA-layer|1.0056×|
|e2e-prefill|1.0631×|
|decode-kernel|1.1274×|
|decode-KDA-layer|1.0272×|
|e2e-decode|1.0137×|
|e2e-total|1.0271×|

每一项的 baseline 是同一模型加载中的 fixed_A/fixed_B 毫秒均值，再除以 fixed_optimized；先在进程内配对，再跨 18 组取几何平均。layer1 core 是七指标的 kernel 口径；先前全模型 20 个 KDA core 累计的 prefill/decode GM 分别是 2.1064× / 1.1367×，作为补充指标保留。

## 各负载明细

### S_B1（B=1，输入 tokens=[326]）

|指标|baseline 中位 ms|AMX 中位 ms|配对收益|三进程收益范围|
|---|---:|---:|---:|---:|
|prefill-kernel|1.325|0.804|1.6453×|1.310–2.064×|
|prefill-KDA-layer|12.787|11.936|1.0194×|0.903–1.096×|
|e2e-prefill|311.555|300.513|1.0389×|1.001–1.067×|
|decode-kernel|7.164|6.577|1.0828×|1.062–1.098×|
|decode-KDA-layer|246.149|244.015|1.0092×|1.001–1.018×|
|e2e-decode|6627.401|6646.881|1.0019×|0.993–1.009×|
|e2e-total|6938.956|6952.983|1.0035×|0.993–1.012×|

### M_B1（B=1，输入 tokens=[1286]）

|指标|baseline 中位 ms|AMX 中位 ms|配对收益|三进程收益范围|
|---|---:|---:|---:|---:|
|prefill-kernel|4.848|2.533|1.6971×|1.508–1.914×|
|prefill-KDA-layer|78.050|85.535|0.9561×|0.882–1.009×|
|e2e-prefill|2017.878|1966.297|1.0550×|1.004–1.140×|
|decode-kernel|7.548|7.079|1.0761×|1.064–1.098×|
|decode-KDA-layer|255.387|254.966|1.0054×|1.001–1.013×|
|e2e-decode|10080.400|9917.731|1.0023×|0.990–1.016×|
|e2e-total|12243.417|11815.497|1.0117×|0.998–1.036×|

### L_B1（B=1，输入 tokens=[6843]）

|指标|baseline 中位 ms|AMX 中位 ms|配对收益|三进程收益范围|
|---|---:|---:|---:|---:|
|prefill-kernel|20.825|12.004|1.8809×|1.513–2.535×|
|prefill-KDA-layer|518.338|497.877|0.9797×|0.793–1.139×|
|e2e-prefill|11999.804|12242.812|1.0239×|0.975–1.058×|
|decode-kernel|7.434|6.599|1.1088×|1.049–1.148×|
|decode-KDA-layer|246.319|243.208|1.0214×|0.992–1.037×|
|e2e-decode|6850.187|6832.957|1.0135×|1.003–1.028×|
|e2e-total|19220.074|19072.509|1.0202×|0.987–1.038×|

### M_B4_equal（B=4，输入 tokens=[1286, 1286, 1286, 1286]）

|指标|baseline 中位 ms|AMX 中位 ms|配对收益|三进程收益范围|
|---|---:|---:|---:|---:|
|prefill-kernel|20.131|8.104|2.4744×|2.233–2.757×|
|prefill-KDA-layer|439.304|422.180|0.9944×|0.924–1.041×|
|e2e-prefill|8433.939|8209.036|1.0392×|1.024–1.067×|
|decode-kernel|11.879|10.056|1.1729×|1.109–1.220×|
|decode-KDA-layer|433.593|400.767|1.0798×|1.054–1.094×|
|e2e-decode|11798.803|11219.251|1.0349×|0.992–1.063×|
|e2e-total|20232.742|19428.287|1.0363×|1.020–1.048×|

### M_B8_equal（B=8，输入 tokens=[1286, 1286, 1286, 1286, 1286, 1286, 1286, 1286]）

|指标|baseline 中位 ms|AMX 中位 ms|配对收益|三进程收益范围|
|---|---:|---:|---:|---:|
|prefill-kernel|37.998|19.567|2.0563×|1.768–2.557×|
|prefill-KDA-layer|956.890|895.434|1.0774×|0.945–1.309×|
|e2e-prefill|14199.864|13700.607|1.2044×|0.963–1.531×|
|decode-kernel|21.846|19.098|1.1669×|1.142–1.196×|
|decode-KDA-layer|664.885|647.734|1.0224×|0.994–1.047×|
|e2e-decode|17941.088|15468.247|1.0701×|0.774–1.332×|
|e2e-total|34187.170|28786.335|1.1098×|0.999–1.188×|

### M_B4_ragged（B=4，输入 tokens=[326, 624, 1286, 2908]）

|指标|baseline 中位 ms|AMX 中位 ms|配对收益|三进程收益范围|
|---|---:|---:|---:|---:|
|prefill-kernel|19.228|6.926|2.9384×|2.462–3.711×|
|prefill-KDA-layer|420.064|404.932|1.0108×|0.848–1.160×|
|e2e-prefill|8425.386|8200.336|1.0276×|1.008–1.048×|
|decode-kernel|11.892|10.096|1.1610×|1.137–1.201×|
|decode-KDA-layer|428.141|420.658|1.0270×|1.015–1.034×|
|e2e-decode|11818.891|11015.523|0.9627×|0.788–1.078×|
|e2e-total|20331.460|19728.813|0.9858×|0.872–1.049×|

## 校验与使用限制

- e2e-total 的每一组配对及 18 组 GM 与已发布的请求 E2E 完全一致；四项 layer1 的 core/layer 指标也与原分析对应值一致。
- 所有原始 54 个 cohort、18 个配对和实际执行 batch 几何通过原 AUDIT；baseline A/B 的输出相同。AMX 与 baseline 的输出序列有不一致，额外的 E2E 变化不能自动归因于 core。
- 先前 TTFT 是独立计算的请求 TTFT 中位数；这里的 e2e-prefill 选取 E2E 中位的同一请求，保证它与 e2e-decode、e2e-total 使用一致的请求边界。TPOT 继续作为辅助吞吐指标。
- K3 单层实验只具备 kernel 与完整 layer 时钟；没有 K3 全模型 E2E 测量，七指标表中对应 E2E 项应记为 N/A。

原始审计：reports/kda_system/serving_layer_ablation_20261126/a3b_e2e_v2/AUDIT.json。逐臂原始时钟与配对结果：seven_metrics.json；扁平结果：seven_metrics.csv。
