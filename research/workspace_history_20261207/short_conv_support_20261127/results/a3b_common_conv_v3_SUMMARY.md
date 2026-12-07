# A3B KDA core with common optimized short convolution

The tuned GPU-flow CPU port and final AMX core use the same direct prefill and fused AVX-512 decode convolution. All seven primary metrics use the frozen selected layer1 and median-request boundaries. Each process compares the reference A/B mean with the candidate; the table shows a geometric mean across case/load cells passing actual-geometry and baseline A/B output checks. Instrumented diagnostic clocks are excluded.

|Metric|Core gain (16/18 matched cells)|
|---|---:|
|prefill-kernel|2.0547×|
|prefill-KDA-layer|1.1168×|
|e2e-prefill|1.0827×|
|decode-kernel|1.1545×|
|decode-KDA-layer|1.0317×|
|e2e-decode|1.0286×|
|e2e-total|1.0406×|

The table is a validated subset; excluded cells remain in raw results and have no causal local comparison.

## As-served E2E with scheduling effects

|Metric|Core gain, all cells|
|---|---:|
|e2e-prefill|1.0974×|
|e2e-decode|1.0443×|
|e2e-total|1.0576×|

## Per-case seven metrics

|Case|Metric|N processes|Baseline ms|Candidate ms|Paired GM|Process range|A/A median Δ ms|
|---|---|---:|---:|---:|---:|---:|---:|
|S_B1|prefill-kernel|3|1.33|0.69|1.937×|1.896–1.976×|0.04|
|S_B1|prefill-KDA-layer|3|11.46|11.16|1.035×|1.027–1.042×|0.22|
|S_B1|e2e-prefill|3|287.04|273.80|1.060×|1.039–1.094×|7.17|
|S_B1|decode-kernel|3|6.22|5.72|1.096×|1.080–1.119×|0.13|
|S_B1|decode-KDA-layer|3|201.15|200.51|0.996×|0.993–1.003×|2.44|
|S_B1|e2e-decode|3|5762.38|5743.78|0.999×|0.996–1.003×|55.78|
|S_B1|e2e-total|3|6081.94|6035.76|1.001×|0.998–1.008×|62.95|
|M_B1|prefill-kernel|3|4.50|2.49|1.846×|1.524–2.289×|0.75|
|M_B1|prefill-KDA-layer|3|75.75|52.56|1.245×|1.086–1.441×|13.48|
|M_B1|e2e-prefill|3|1507.85|1373.80|1.075×|0.996–1.137×|127.44|
|M_B1|decode-kernel|3|6.32|5.81|1.103×|1.074–1.144×|0.14|
|M_B1|decode-KDA-layer|3|206.71|204.85|1.004×|0.991–1.011×|5.68|
|M_B1|e2e-decode|3|8972.24|8985.33|0.995×|0.977–1.014×|124.24|
|M_B1|e2e-total|3|10621.65|10359.12|1.009×|0.980–1.025×|212.42|
|L_B1|prefill-kernel|3|23.34|12.88|1.783×|1.759–1.818×|3.06|
|L_B1|prefill-KDA-layer|3|421.83|365.71|1.118×|1.050–1.156×|65.92|
|L_B1|e2e-prefill|3|9994.66|9579.67|1.033×|1.007–1.051×|163.33|
|L_B1|decode-kernel|3|6.06|5.68|1.088×|1.030–1.135×|0.12|
|L_B1|decode-KDA-layer|3|197.38|197.29|0.996×|0.964–1.016×|1.55|
|L_B1|e2e-decode|3|5826.23|5867.65|0.998×|0.989–1.014×|77.45|
|L_B1|e2e-total|3|15831.78|15345.31|1.020×|1.000–1.032×|279.41|
|M_B4_equal|prefill-kernel|3|18.83|7.71|2.262×|2.049–2.443×|1.25|
|M_B4_equal|prefill-KDA-layer|3|257.05|236.48|1.159×|1.029–1.394×|8.09|
|M_B4_equal|e2e-prefill|3|5699.11|5393.36|1.034×|0.986–1.115×|378.68|
|M_B4_equal|decode-kernel|3|10.16|8.36|1.235×|1.215–1.272×|0.37|
|M_B4_equal|decode-KDA-layer|3|351.12|311.43|1.118×|1.109–1.127×|5.71|
|M_B4_equal|e2e-decode|3|9958.75|8677.73|1.154×|1.148–1.157×|569.64|
|M_B4_equal|e2e-total|3|15784.17|14038.08|1.107×|1.090–1.141×|472.65|
|M_B8_equal|prefill-kernel|1|33.06|14.50|2.281×|2.281–2.281×|3.54|
|M_B8_equal|prefill-KDA-layer|1|568.75|523.09|1.087×|1.087–1.087×|6.31|
|M_B8_equal|e2e-prefill|1|8633.84|5494.92|1.571×|1.571–1.571×|10.60|
|M_B8_equal|decode-kernel|1|14.21|11.65|1.220×|1.220–1.220×|0.30|
|M_B8_equal|decode-KDA-layer|1|354.84|359.52|0.987×|0.987–0.987×|1.18|
|M_B8_equal|e2e-decode|1|14583.36|16966.62|0.860×|0.860–0.860×|575.02|
|M_B8_equal|e2e-total|1|23217.20|22461.54|1.034×|1.034–1.034×|585.62|
|M_B4_ragged|prefill-kernel|3|19.63|7.48|2.451×|2.222–2.624×|2.19|
|M_B4_ragged|prefill-KDA-layer|3|251.49|244.76|1.050×|0.976–1.128×|33.55|
|M_B4_ragged|e2e-prefill|3|5547.93|5090.57|1.079×|1.052–1.102×|250.06|
|M_B4_ragged|decode-kernel|3|10.26|8.38|1.239×|1.225–1.263×|0.53|
|M_B4_ragged|decode-KDA-layer|3|357.37|334.47|1.065×|1.063–1.068×|11.43|
|M_B4_ragged|e2e-decode|3|10834.15|9883.60|1.069×|1.046–1.096×|489.20|
|M_B4_ragged|e2e-total|3|16188.52|14974.17|1.072×|1.058–1.081×|309.08|

## Attribution controls

Actual forward geometry differs within baseline A/B in 2 case/process cells.
Actual forward geometry fails the A/B/candidate match in 2 case/process cells out of 18.
Baseline A/B output IDs agree in 52/57 requests; 1 case/process cells fail the A/B output control.
Campaign terminal validation: complete=False; error=AssertionError((1, 'M_B8_equal', 'baseline A/B output divergence')).
Dispatch audit: both core arms execute direct prefill and interleaved-v5 decode once in each of 20 KDA layers per forward; no silent reference fallback.
- core_only: 24/57 output token sequences exactly match reference A.

## Separate B4 stage diagnosis

These instrumented clocks are excluded from the seven main gains. The layer estimate substitutes only measured core time, keeping other stages fixed.

|Rep|Phase|Conv share|Core share|Core ratio|Amdahl layer estimate|Profiled layer ratio|Unprofiled paired layer ratio|
|---:|---|---:|---:|---:|---:|---:|---:|
|0|prefill|16.5%|6.1%|2.121×|1.033×|0.965×|1.394×|
|0|decode|6.1%|2.9%|1.217×|1.005×|1.080×|1.109×|
|1|prefill|16.5%|6.7%|2.245×|1.038×|0.991×|1.087×|
|1|decode|6.0%|3.0%|1.238×|1.006×|1.085×|1.119×|
|2|prefill|16.7%|6.2%|2.284×|1.036×|1.065×|1.029×|
|2|decode|6.0%|2.9%|1.225×|1.005×|1.115×|1.127×|

Batch kernel/layer clocks are cumulative across each offered cohort; E2E is the median request. Output or execution-geometry changes limit causal attribution of E2E differences.
