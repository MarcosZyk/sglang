# Kimi-K3 trained decoder layer0 short-convolution ablation

Both arms use the same final AMX recurrence core. Only the three trained W=4 Q/K/V short convolutions change. Three independent Docker processes; A/B controls within each process. The one-token replayed decode invokes the harness's prefill-style convolution call; it does not exercise the SGLang decode convolution operator. No full K3 serving run.

|Case|Conv baseline ms|Conv direct ms|Conv paired GM|Conv paired range|Conv share|Amdahl layer estimate|Layer paired GM|Core paired GM|Baseline A/A range|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|chat_square|9.22|2.52|3.603×|3.461–3.696×|6.3%|1.048×|1.011×|1.049×|0.6%–7.1%|
|large_observation|156.42|20.52|10.091×|7.203–18.721×|19.4%|1.203×|1.184×|1.033×|0.7%–2.6%|
|ragged_batch|18.72|3.05|6.092×|5.973–6.179×|5.7%|1.050×|1.034×|1.007×|1.6%–3.7%|
|replayed_decode_b4|11.78|2.33|5.015×|4.928–5.063×|37.8%|1.435×|1.532×|1.212×|2.4%–3.7%|

The Amdahl estimate substitutes only the convolution median into the baseline layer median; paired layer gains can differ because the remaining work and cache behavior also vary. The unchanged recurrence core ratios are null controls, not KDA core speedups.

## Seven-metric boundary

|Metric|K3 result|
|---|---:|
|prefill-kernel|1.029×|
|prefill-KDA-layer|1.074×|
|e2e-prefill|N/A: no K3 full serving|
|decode-kernel|1.212×|
|decode-KDA-layer|1.532×|
|e2e-decode|N/A: no K3 full serving|
|e2e-total|N/A: no K3 full serving|

All trained-layer outputs and recurrent states pass the existing normalized-RMS oracle threshold of 0.02. High A/A ratios remain visible in the table; no E2E claim is made.
