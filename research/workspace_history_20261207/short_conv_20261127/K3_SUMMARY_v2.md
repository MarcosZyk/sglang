# Kimi-K3 trained decoder layer0 short-convolution ablation

Both arms use the same final AMX recurrence core. Only the three trained W=4 Q/K/V short convolutions change. Three independent Docker processes; A/B controls within each process. No full K3 serving run.

|Case|Conv baseline ms|Conv direct ms|Conv paired GM|Conv paired range|Conv share|Amdahl layer estimate|Layer paired GM|Core paired GM|Baseline A/A range|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|chat_square|8.82|2.45|3.573×|3.485–3.674×|6.0%|1.046×|1.028×|1.015×|1.4%–4.1%|
|large_observation|158.88|27.47|9.291×|5.680–24.414×|19.1%|1.188×|1.142×|0.984×|0.2%–3.0%|
|ragged_batch|18.61|3.10|6.170×|5.964–6.599×|5.6%|1.049×|1.069×|0.996×|1.8%–5.3%|
|replayed_decode_b4|11.15|2.23|4.956×|4.751–5.155×|44.3%|1.550×|1.602×|1.069×|0.4%–3.0%|

The Amdahl estimate substitutes only the convolution median into the baseline layer median; paired layer gains can differ because the remaining work and cache behavior also vary. The unchanged recurrence core ratios are null controls, not KDA core speedups.

## Seven-metric boundary

|Metric|K3 result|
|---|---:|
|prefill-kernel|0.998×|
|prefill-KDA-layer|1.078×|
|e2e-prefill|N/A: no K3 full serving|
|decode-kernel|1.069×|
|decode-KDA-layer|1.602×|
|e2e-decode|N/A: no K3 full serving|
|e2e-total|N/A: no K3 full serving|

All trained-layer outputs and recurrent states pass the existing normalized-RMS oracle threshold of 0.02. High A/A ratios remain visible in the table; no E2E claim is made.
