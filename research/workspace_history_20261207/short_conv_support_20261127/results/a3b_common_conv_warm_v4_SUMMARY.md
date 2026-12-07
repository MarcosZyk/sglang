# A3B KDA core with common optimized short convolution

The tuned GPU-flow CPU port and final AMX core use the same direct prefill and fused AVX-512 decode convolution. Timed workloads are unchanged from the frozen six-case plan; each arm receives an eight-token same-shape warmup before each timed case. Each process compares the reference A/B mean with the candidate after actual-geometry and baseline A/B output checks. Instrumented diagnostic clocks are excluded.

|Metric|Core gain on 5/6 complete cases (15/18 cells)|
|---|---:|
|prefill-kernel|1.9918×|
|prefill-KDA-layer|1.0428×|
|e2e-prefill|1.0278×|
|decode-kernel|1.2175×|
|decode-KDA-layer|1.0390×|
|e2e-decode|1.0464×|
|e2e-total|1.0348×|

No complete six-case matrix GM is reported. The table is a balanced complete-case subset; excluded cases remain in the per-case and as-served reports.

## All validated cells (descriptive pooled GM)

|Metric|Core gain (16/18 cells)|
|---|---:|
|prefill-kernel|2.0117×|
|prefill-KDA-layer|1.0430×|
|e2e-prefill|1.0665×|
|decode-kernel|1.2010×|
|decode-KDA-layer|1.0350×|
|e2e-decode|1.0227×|
|e2e-total|1.0339×|

## A/A 5% sensitivity screen

This post-analysis, per-metric screen is descriptive and can weight cases unequally; it does not replace the primary complete-case matrix.

|Metric|Primary GM|A/A ≤5% GM|Qualifying cells|
|---|---:|---:|---:|
|prefill-kernel|1.9918×|2.0899×|6/15|
|prefill-KDA-layer|1.0428×|1.0215×|11/15|
|e2e-prefill|1.0278×|1.0374×|12/15|
|decode-kernel|1.2175×|1.1526×|12/15|
|decode-KDA-layer|1.0390×|1.0373×|14/15|
|e2e-decode|1.0464×|1.0266×|12/15|
|e2e-total|1.0348×|1.0348×|15/15|

## As-served E2E with scheduling effects

|Metric|Core gain, all cells|
|---|---:|
|e2e-prefill|1.0796×|
|e2e-decode|1.0205×|
|e2e-total|1.0358×|

## Per-case seven metrics

|Case|Metric|N processes|Baseline ms|Candidate ms|Paired GM|Process range|A/A median Δ ms|A/A max Δ %|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|S_B1|prefill-kernel|3|1.37|0.70|1.914×|1.775–2.004×|0.20|21.8%|
|S_B1|prefill-KDA-layer|3|11.94|11.27|1.115×|1.022–1.223×|1.95|33.6%|
|S_B1|e2e-prefill|3|290.01|274.86|1.061×|1.048–1.077×|5.57|2.9%|
|S_B1|decode-kernel|3|6.36|5.59|1.149×|1.113–1.223×|0.18|8.7%|
|S_B1|decode-KDA-layer|3|201.91|197.85|1.019×|0.981–1.056×|2.67|2.9%|
|S_B1|e2e-decode|3|5753.39|5697.57|1.007×|1.001–1.012×|41.36|2.4%|
|S_B1|e2e-total|3|6043.39|5971.25|1.010×|1.002–1.015×|43.18|2.3%|
|M_B1|prefill-kernel|3|4.56|2.91|1.693×|1.476–2.074×|1.14|33.8%|
|M_B1|prefill-KDA-layer|3|60.08|58.17|1.061×|1.025–1.085×|1.97|20.5%|
|M_B1|e2e-prefill|3|1458.34|1401.00|1.036×|1.009–1.059×|23.83|2.5%|
|M_B1|decode-kernel|3|6.41|5.68|1.115×|1.082–1.176×|0.13|6.1%|
|M_B1|decode-KDA-layer|3|207.72|198.49|1.014×|0.992–1.053×|1.59|1.1%|
|M_B1|e2e-decode|3|5781.77|5818.22|1.003×|0.990–1.013×|65.45|1.2%|
|M_B1|e2e-total|3|7261.99|7219.21|1.010×|1.000–1.017×|70.49|1.2%|
|L_B1|prefill-kernel|3|23.13|11.98|1.792×|1.554–1.947×|3.06|13.4%|
|L_B1|prefill-KDA-layer|3|388.30|389.10|1.009×|0.988–1.024×|3.16|3.3%|
|L_B1|e2e-prefill|3|10027.15|9926.82|1.015×|1.010–1.021×|64.59|0.7%|
|L_B1|decode-kernel|3|6.35|5.54|1.466×|1.084–2.421×|0.20|104.1%|
|L_B1|decode-KDA-layer|3|202.66|202.14|1.022×|0.986–1.064×|8.82|12.8%|
|L_B1|e2e-decode|3|5971.80|5990.48|1.008×|0.996–1.033×|124.06|2.1%|
|L_B1|e2e-total|3|16211.12|16024.82|1.013×|1.007–1.021×|72.80|1.2%|
|M_B4_equal|prefill-kernel|3|19.72|8.12|2.219×|1.887–2.474×|0.68|20.3%|
|M_B4_equal|prefill-KDA-layer|3|267.08|264.69|1.028×|1.009–1.064×|1.79|8.1%|
|M_B4_equal|e2e-prefill|3|5804.21|6027.71|0.985×|0.943–1.053×|12.20|13.5%|
|M_B4_equal|decode-kernel|3|10.34|8.99|1.173×|1.093–1.217×|0.04|2.8%|
|M_B4_equal|decode-KDA-layer|3|350.04|321.08|1.089×|1.077–1.097×|3.82|1.2%|
|M_B4_equal|e2e-decode|3|10298.99|8796.45|1.139×|1.079–1.185×|132.72|6.2%|
|M_B4_equal|e2e-total|3|15956.06|14824.15|1.078×|1.070–1.088×|120.51|1.0%|
|M_B8_equal|prefill-kernel|1|34.47|14.77|2.334×|2.334–2.334×|5.32|15.4%|
|M_B8_equal|prefill-KDA-layer|1|557.51|532.91|1.046×|1.046–1.046×|16.77|3.0%|
|M_B8_equal|e2e-prefill|1|10252.60|5518.97|1.858×|1.858–1.858×|2858.03|27.9%|
|M_B8_equal|decode-kernel|1|19.99|20.43|0.978×|0.978–0.978×|0.58|2.9%|
|M_B8_equal|decode-KDA-layer|1|550.37|563.91|0.976×|0.976–0.976×|2.71|0.5%|
|M_B8_equal|e2e-decode|1|11322.45|15623.13|0.725×|0.725–0.725×|3326.84|29.4%|
|M_B8_equal|e2e-total|1|21575.05|21142.10|1.020×|1.020–1.020×|468.81|2.2%|
|M_B4_ragged|prefill-kernel|3|20.37|7.65|2.432×|2.114–2.663×|0.40|5.7%|
|M_B4_ragged|prefill-KDA-layer|3|269.02|284.33|1.004×|0.946–1.075×|3.92|2.1%|
|M_B4_ragged|e2e-prefill|3|5961.59|5953.23|1.043×|1.001–1.124×|615.88|12.7%|
|M_B4_ragged|decode-kernel|3|10.26|8.47|1.214×|1.207–1.227×|0.18|2.5%|
|M_B4_ragged|decode-KDA-layer|3|352.12|336.08|1.053×|1.026–1.071×|4.75|1.8%|
|M_B4_ragged|e2e-decode|3|10497.64|9416.32|1.081×|1.011–1.120×|584.34|6.1%|
|M_B4_ragged|e2e-total|3|16459.23|15369.55|1.065×|1.047–1.077×|175.32|1.2%|

## Per-case as-served E2E, all scheduled cohorts

These ratios include every model load and any changed forward scheduling; they are descriptive request-level observations.

|Case|Metric|N processes|Baseline ms|Candidate ms|Paired GM|Process range|A/A max Δ %|
|---|---|---:|---:|---:|---:|---:|---:|
|S_B1|e2e-prefill|3|290.01|274.86|1.061×|1.048–1.077×|2.9%|
|S_B1|e2e-decode|3|5753.39|5697.57|1.007×|1.001–1.012×|2.4%|
|S_B1|e2e-total|3|6043.39|5971.25|1.010×|1.002–1.015×|2.3%|
|M_B1|e2e-prefill|3|1458.34|1401.00|1.036×|1.009–1.059×|2.5%|
|M_B1|e2e-decode|3|5781.77|5818.22|1.003×|0.990–1.013×|1.2%|
|M_B1|e2e-total|3|7261.99|7219.21|1.010×|1.000–1.017×|1.2%|
|L_B1|e2e-prefill|3|10027.15|9926.82|1.015×|1.010–1.021×|0.7%|
|L_B1|e2e-decode|3|5971.80|5990.48|1.008×|0.996–1.033×|2.1%|
|L_B1|e2e-total|3|16211.12|16024.82|1.013×|1.007–1.021×|1.2%|
|M_B4_equal|e2e-prefill|3|5804.21|6027.71|0.985×|0.943–1.053×|13.5%|
|M_B4_equal|e2e-decode|3|10298.99|8796.45|1.139×|1.079–1.185×|6.2%|
|M_B4_equal|e2e-total|3|15956.06|14824.15|1.078×|1.070–1.088×|1.0%|
|M_B8_equal|e2e-prefill|3|9942.82|5518.97|1.381×|1.068–1.858×|41.8%|
|M_B8_equal|e2e-decode|3|14788.30|16742.62|0.900×|0.725–1.139×|30.5%|
|M_B8_equal|e2e-total|3|21891.46|22094.64|1.040×|0.991–1.114×|7.1%|
|M_B4_ragged|e2e-prefill|3|5961.59|5953.23|1.043×|1.001–1.124×|12.7%|
|M_B4_ragged|e2e-decode|3|10497.64|9416.32|1.081×|1.011–1.120×|6.1%|
|M_B4_ragged|e2e-total|3|16459.23|15369.55|1.065×|1.047–1.077×|1.2%|

## Attribution controls

Actual forward geometry differs within baseline A/B in 2 case/process cells.
Actual forward geometry fails the A/B/candidate match in 2 case/process cells out of 18.
Baseline A/B output IDs agree in 57/57 requests; 0 case/process cells fail the A/B output control.
Campaign terminal validation: complete=True; error=None.
Dispatch audit: both core arms execute direct prefill and interleaved-v5 decode once in each of 20 KDA layers per forward; no silent reference fallback.
- core_only: 24/57 output token sequences exactly match reference A.

## Separate B4 stage diagnosis

These instrumented clocks are excluded from the seven main gains. The layer estimate substitutes only measured core time, keeping other stages fixed.

|Rep|Phase|Conv share|Core share|Core ratio|Amdahl layer estimate|Profiled layer ratio|Unprofiled paired layer ratio|
|---:|---|---:|---:|---:|---:|---:|---:|
|0|prefill|16.7%|6.9%|2.226×|1.039×|1.002×|1.064×|
|0|decode|5.9%|3.0%|1.178×|1.004×|1.097×|1.077×|
|1|prefill|17.8%|8.0%|2.372×|1.049×|1.082×|1.014×|
|1|decode|6.1%|3.1%|1.218×|1.006×|1.092×|1.092×|
|2|prefill|19.2%|6.1%|2.392×|1.037×|1.062×|1.009×|
|2|decode|6.2%|2.9%|1.179×|1.004×|1.086×|1.097×|

Batch kernel/layer clocks are cumulative across each offered cohort; E2E is the median request. Output or execution-geometry changes limit causal attribution of E2E differences.
