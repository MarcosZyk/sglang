# Four-arm materialization and core transfer

Main 24/24 cohorts; complete four-arm groups 6/6; numerical diagnostics 2/2. One model process, three temporal rounds.

All arms share compatibility fixes, FP32 states and unchanged libraries. Reference A/A uses original safe-gate materialization. The materialization arm uses the reference core with owned-storage in-place safe-gate preparation. Flow uses the same preparation with model-confirmed B1 caller8 and balanced ragged prefill; B4 decode remains reference. Timed wrapper is preparation + core + post-inner return tail, distinct from the complete KDA attention module and complete model forward.

|Case|Comparison|Prefill preparation|Prefill wrapper|Prefill model|Decode core|Decode wrapper|Decode model|E2E|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|M_B1|materialization_vs_baseline|4.9043×|3.2778×|1.1296×|1.0460×|0.9680×|1.1310×|1.1305×|
|M_B1|flow_vs_materialization|1.1194×|1.0753×|1.0046×|1.6656×|1.2638×|1.0060×|1.0058×|
|M_B1|flow_vs_baseline|5.4897×|3.5248×|1.1348×|1.7422×|1.2234×|1.1378×|1.1371×|
|M_B4_ragged|materialization_vs_baseline|4.1014×|2.3121×|1.0862×|1.0710×|1.0021×|1.0034×|1.0580×|
|M_B4_ragged|flow_vs_materialization|0.9710×|1.0881×|1.0010×|1.0031×|0.9872×|0.9801×|0.9936×|
|M_B4_ragged|flow_vs_baseline|3.9824×|2.5159×|1.0873×|1.0743×|0.9893×|0.9834×|1.0513×|

Ratios use paired A/A midpoint for baseline comparisons and the materialization arm for the core-only comparison. Raw latency totals, per-round ratios and reference A/A differences are retained in latency_contrasts.csv. Numerical diagnostics carry no timings and are excluded from the main results. Actual raw-gate dtype, shape, strides and owned-storage receipts are retained per ordered call.
