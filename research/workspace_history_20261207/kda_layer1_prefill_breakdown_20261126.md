# A3B decoder layer1 prefill：KDA core 外围耗时

主实验：六种既有负载、三次独立模型加载，每次 fixed_A / optimized / fixed_B 配对；阶段插桩诊断：同一六种负载、一次独立 Docker 模型加载。layer1 是完整 decoder layer，包含 KDA attention、残差、norm 和 MoE。以下两组时钟不能混用作收益比值。

## 七指标主实验（配对几何平均）

|指标|收益|
|---|---:|
|prefill-kernel|2.0693×|
|prefill-KDA-layer|1.0056×|
|e2e-prefill|1.0631×|
|decode-kernel|1.1274×|
|decode-KDA-layer|1.0272×|
|e2e-decode|1.0137×|
|e2e-total|1.0271×|

## core 的层级占比与理论层收益

|负载|输入 tokens|主实验 core 占 layer|prefill-kernel|只改变 core 预测 layer|实测 prefill-KDA-layer|
|---|---|---:|---:|---:|---:|
|S_B1|326|10.4%|1.645×|1.042×|1.019×|
|M_B1|1286|6.2%|1.697×|1.024×|0.956×|
|L_B1|6843|4.0%|1.881×|1.022×|0.980×|
|M_B4_equal|1286, 1286, 1286, 1286|4.6%|2.474×|1.028×|0.994×|
|M_B8_equal|1286, 1286, 1286, 1286, 1286, 1286, 1286, 1286|4.0%|2.056×|1.021×|1.077×|
|M_B4_ragged|326, 624, 1286, 2908|4.6%|2.938×|1.033×|1.011×|

所有 18 个配对的 core-only 反事实为 1.0285×，实测 layer 为 1.0056×。逐配对相减所得的非 core 时钟比值 GM 是 0.9769×；这是观测到的非 core 变化，不应归因于 KDA core 版本。M_B4_equal 的主实验中，core 中位时钟 20.13→8.10 ms，节省约 12 ms；同负载完整层约 439 ms，baseline A/B 完整层差值中位为 13.36 ms。

## 模块级诊断：M_B4_equal

单次模型加载中，同一 baseline 的 fixed_A 与 fixed_B 平均；完整 prefill layer1 累计 480.42 ms。原始请求 B=4，由 SGLang 执行成 B4 的 4096 token chunk 加 B1 的 1048 token chunk。以下分量不重叠。

|分量|ms|占完整 layer1|
|---|---:|---:|
|短卷积|244.84|51.0%|
|MoE|85.37|17.8%|
|fused QKV/FG 投影|59.69|12.4%|
|KDA gate/beta 参数准备|36.95|7.7%|
|输出 RMS gate + o_proj|9.27|1.9%|
|attention 其余与层残差/norm|25.81|5.4%|
|KDA recurrence core|18.48|3.8%|

MoE 中 routed experts 为 80.61 ms，占完整层 16.8%；router、top-k 和 shared experts 都包含在 MoE 总项。短卷积的 B4 chunk 约 215.1 ms，占这组卷积时间约 88%。

## 其他诊断几何（同一 baseline A/B 平均）

|负载|layer1 ms|卷积|MoE|投影|准备|core|A/B 层时钟差|
|---|---:|---:|---:|---:|---:|---:|---:|
|S_B1|13.8|14.1%|52.1%|8.5%|4.2%|11.5%|12.8%|
|M_B4_equal|480.4|51.0%|17.8%|12.4%|7.7%|3.8%|5.7%|
|M_B8_equal|965.7|50.2%|16.9%|10.9%|9.5%|3.9%|3.9%|
|M_B4_ragged|444.8|48.0%|19.1%|12.0%|8.8%|3.9%|2.2%|

M_B1、L_B1 的本次诊断 A/B 层时钟差分别约 64% / 21%（按 A/B 均值作分母），不用于精确模块占比结论。主实验的三次独立模型加载继续作为收益口径。

## 路径与限制

`resident_bridge_v3.py` 的 prefill 短卷积专用路径要求 `len(cache_indices)==1`。B>1 时回退到 `fp32_conv.py`，逐序列执行 FP32 depthwise/grouped `torch.nn.functional.conv1d`，包含 FP32 转换、扩展窗口、SiLU 和状态写回。此次 AMX redesign 只改变 recurrence core，未改变上述卷积、投影或 MoE。`full_revalidation_runtime.py` 仅在 layer1 prefill 开启子模块时钟；计时数据只做组成诊断，不与主实验绝对时间拼接。主实验 baseline A/B 输出一致，候选与 baseline 有输出序列差异；MoE 专家选择未被直接记录，因此非 core 变化无法归给特定路由。

数据：本地 `kda_layer1_prefill_profile_20261126.jsonl`（远端 `reports/kda_system/serving_layer_ablation_20261126/layer1_prefill_breakdown_20261126/profile_diag_v1/profile.jsonl`）、本地 `kda_seven_metric_review_20261126.json`；远端诊断插件同目录。诊断共 18 个 A/候选/B measurement、36 个实际 prefill forward；三臂的实际 prefill batch、token 和 chunk 几何逐项一致。Docker image sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503；SGLang 0.5.22；BF16；64 个物理核；模型 revision e1df551a447157d4658b573f9a695d57658590e9。
