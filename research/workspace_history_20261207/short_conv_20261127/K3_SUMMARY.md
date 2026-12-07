# Kimi-K3 trained decoder layer0 short-convolution ablation

Both arms use the same final AMX recurrence core. Only the three trained W=4 Q/K/V short convolutions change. Three independent Docker processes; A/B controls within each process. No full K3 serving run.

|Case|Conv baseline ms|Conv direct ms|Conv paired GM|Layer paired GM|Core paired GM|Baseline A/A range|
|---|---:|---:|---:|---:|---:|---:|
|chat_square|8.94|2.51|3.617×|1.030×|1.032×|2.8%–6.0%|
|large_observation|172.29|28.05|5.949×|1.182×|1.038×|2.3%–7.7%|
|ragged_batch|17.67|3.03|5.813×|1.046×|0.990×|0.5%–1.6%|
|replayed_decode_b4|11.27|2.30|4.922×|1.519×|1.218×|1.2%–6.4%|

## Seven-metric boundary

|Metric|K3 result|
|---|---:|
|prefill-kernel|1.020×|
|prefill-KDA-layer|1.084×|
|e2e-prefill|N/A: no K3 full serving|
|decode-kernel|1.218×|
|decode-KDA-layer|1.519×|
|e2e-decode|N/A: no K3 full serving|
|e2e-total|N/A: no K3 full serving|

All trained-layer outputs and recurrent states pass the existing normalized-RMS oracle threshold of 0.02. High A/A ratios remain visible in the table; no E2E claim is made.
