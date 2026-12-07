# A3B KDA core × short convolution factorial

Seven primary metrics use the frozen selected layer1 and median-request boundaries. Values are baseline A/B mean divided by each candidate within one model load, then geometric mean across geometry-matched cells. The diagnostic conv timers are excluded from these gains.

|Metric|Core only (18/18)|Conv only (17/18)|Both (18/18)|
|---|---:|---:|---:|
|prefill-kernel|2.1381×|1.0348×|2.0506×|
|prefill-KDA-layer|1.0687×|1.4564×|1.5483×|
|e2e-prefill|1.0466×|1.3640×|1.5364×|
|decode-kernel|1.1329×|1.1313×|1.2963×|
|decode-KDA-layer|1.0207×|1.1441×|1.1603×|
|e2e-decode|1.0407×|1.1304×|1.1007×|
|e2e-total|1.0319×|1.2062×|1.2400×|

This is a geometry-matched subset; a variant with fewer than 18 cells has no complete-matrix gain estimate. The excluded cells remain in the raw report.

## As-served E2E with scheduling effects

|Metric|Core only|Conv only|Both|
|---|---:|---:|---:|
|e2e-prefill|1.0466×|1.3498×|1.5364×|
|e2e-decode|1.0407×|1.1343×|1.1007×|
|e2e-total|1.0319×|1.2041×|1.2400×|

## Per-case seven metrics

|Case|Variant|Metric|N processes|Baseline ms|Candidate ms|Paired GM|Process range|A/A median Δ ms|
|---|---|---|---:|---:|---:|---:|---:|---:|
|S_B1|core_only|prefill-kernel|3|1.36|0.69|1.985×|1.844–2.139×|0.14|
|S_B1|core_only|prefill-KDA-layer|3|12.78|12.27|1.078×|1.039–1.145×|0.13|
|S_B1|core_only|e2e-prefill|3|326.50|299.97|1.118×|1.075–1.194×|20.48|
|S_B1|core_only|decode-kernel|3|7.48|6.61|1.093×|1.057–1.161×|0.24|
|S_B1|core_only|decode-KDA-layer|3|250.79|244.79|1.005×|0.989–1.028×|5.07|
|S_B1|core_only|e2e-decode|3|6766.34|6770.38|0.996×|0.983–1.012×|193.38|
|S_B1|core_only|e2e-total|3|7092.84|7069.05|1.001×|0.992–1.016×|185.39|
|S_B1|conv_only|prefill-kernel|3|1.36|1.31|1.047×|1.014–1.096×|0.14|
|S_B1|conv_only|prefill-KDA-layer|3|12.78|11.52|1.133×|1.082–1.212×|0.13|
|S_B1|conv_only|e2e-prefill|3|326.50|286.12|1.168×|1.107–1.260×|20.48|
|S_B1|conv_only|decode-kernel|3|7.48|6.23|1.146×|1.090–1.215×|0.24|
|S_B1|conv_only|decode-KDA-layer|3|250.79|209.20|1.151×|1.096–1.204×|5.07|
|S_B1|conv_only|e2e-decode|3|6766.34|5931.70|1.110×|1.069–1.141×|193.38|
|S_B1|conv_only|e2e-total|3|7092.84|6215.51|1.113×|1.070–1.141×|185.39|
|S_B1|both|prefill-kernel|3|1.36|0.72|1.917×|1.805–2.112×|0.14|
|S_B1|both|prefill-KDA-layer|3|12.78|10.50|1.251×|1.187–1.319×|0.13|
|S_B1|both|e2e-prefill|3|326.50|272.45|1.229×|1.175–1.309×|20.48|
|S_B1|both|decode-kernel|3|7.48|5.70|1.259×|1.223–1.330×|0.24|
|S_B1|both|decode-KDA-layer|3|250.79|207.63|1.178×|1.159–1.208×|5.07|
|S_B1|both|e2e-decode|3|6766.34|5891.09|1.119×|1.073–1.156×|193.38|
|S_B1|both|e2e-total|3|7092.84|6163.54|1.123×|1.076–1.158×|185.39|
|M_B1|core_only|prefill-kernel|3|4.83|2.40|1.953×|1.735–2.145×|1.01|
|M_B1|core_only|prefill-KDA-layer|3|99.72|93.19|1.023×|0.975–1.089×|3.28|
|M_B1|core_only|e2e-prefill|3|2233.30|1969.29|1.077×|1.042–1.134×|69.40|
|M_B1|core_only|decode-kernel|3|7.34|6.76|1.078×|1.059–1.089×|0.18|
|M_B1|core_only|decode-KDA-layer|3|242.22|244.60|1.005×|0.984–1.035×|0.96|
|M_B1|core_only|e2e-decode|3|6742.80|6792.26|1.008×|0.977–1.036×|120.22|
|M_B1|core_only|e2e-total|3|8976.09|8759.06|1.024×|0.992–1.041×|162.73|
|M_B1|conv_only|prefill-kernel|3|4.83|4.25|1.157×|1.055–1.301×|1.01|
|M_B1|conv_only|prefill-KDA-layer|3|99.72|83.63|1.296×|1.192–1.510×|3.28|
|M_B1|conv_only|e2e-prefill|3|2233.30|1532.38|1.373×|1.240–1.561×|69.40|
|M_B1|conv_only|decode-kernel|3|7.34|6.26|1.149×|1.108–1.183×|0.18|
|M_B1|conv_only|decode-KDA-layer|3|242.22|211.67|1.164×|1.144–1.190×|0.96|
|M_B1|conv_only|e2e-decode|3|6742.80|5955.98|1.120×|1.110–1.132×|120.22|
|M_B1|conv_only|e2e-total|3|8976.09|7470.41|1.170×|1.132–1.215×|162.73|
|M_B1|both|prefill-kernel|3|4.83|2.12|2.035×|1.570–2.353×|1.01|
|M_B1|both|prefill-KDA-layer|3|99.72|73.54|1.414×|1.346–1.549×|3.28|
|M_B1|both|e2e-prefill|3|2233.30|1417.22|1.457×|1.307–1.636×|69.40|
|M_B1|both|decode-kernel|3|7.34|6.02|1.174×|1.049–1.253×|0.18|
|M_B1|both|decode-KDA-layer|3|242.22|217.03|1.134×|1.087–1.186×|0.96|
|M_B1|both|e2e-decode|3|6742.80|6057.26|1.115×|1.096–1.144×|120.22|
|M_B1|both|e2e-total|3|8976.09|7474.48|1.178×|1.138–1.237×|162.73|
|L_B1|core_only|prefill-kernel|3|21.18|12.11|1.716×|1.545–1.864×|0.69|
|L_B1|core_only|prefill-KDA-layer|3|572.56|489.59|1.155×|1.042–1.239×|153.74|
|L_B1|core_only|e2e-prefill|3|12788.22|12429.54|1.028×|1.021–1.033×|715.53|
|L_B1|core_only|decode-kernel|3|7.26|6.75|1.058×|1.033–1.076×|0.20|
|L_B1|core_only|decode-KDA-layer|3|243.63|249.73|0.968×|0.958–0.976×|3.99|
|L_B1|core_only|e2e-decode|3|6907.35|6939.91|0.943×|0.832–1.012×|149.70|
|L_B1|core_only|e2e-total|3|19627.98|19187.26|0.992×|0.938–1.023×|945.08|
|L_B1|conv_only|prefill-kernel|3|21.18|23.62|0.859×|0.796–0.986×|0.69|
|L_B1|conv_only|prefill-KDA-layer|3|572.56|381.14|1.470×|1.433–1.502×|153.74|
|L_B1|conv_only|e2e-prefill|3|12788.22|9894.59|1.277×|1.222–1.317×|715.53|
|L_B1|conv_only|decode-kernel|3|7.26|6.23|1.161×|1.123–1.197×|0.20|
|L_B1|conv_only|decode-KDA-layer|3|243.63|213.25|1.158×|1.133–1.191×|3.99|
|L_B1|conv_only|e2e-decode|3|6907.35|6061.80|1.059×|0.910–1.158×|149.70|
|L_B1|conv_only|e2e-total|3|19627.98|15956.39|1.185×|1.078–1.253×|945.08|
|L_B1|both|prefill-kernel|3|21.18|12.65|1.605×|1.547–1.678×|0.69|
|L_B1|both|prefill-KDA-layer|3|572.56|352.38|1.510×|1.446–1.625×|153.74|
|L_B1|both|e2e-prefill|3|12788.22|9387.16|1.310×|1.252–1.362×|715.53|
|L_B1|both|decode-kernel|3|7.26|5.58|1.259×|1.203–1.311×|0.20|
|L_B1|both|decode-KDA-layer|3|243.63|215.92|1.153×|1.128–1.182×|3.99|
|L_B1|both|e2e-decode|3|6907.35|6084.51|1.052×|0.894–1.147×|149.70|
|L_B1|both|e2e-total|3|19627.98|15352.02|1.199×|1.083–1.279×|945.08|
|M_B4_equal|core_only|prefill-kernel|3|18.04|7.16|2.469×|2.042–2.924×|1.30|
|M_B4_equal|core_only|prefill-KDA-layer|3|466.66|452.36|1.039×|1.005–1.081×|22.34|
|M_B4_equal|core_only|e2e-prefill|3|9386.38|8950.65|1.047×|1.002–1.092×|109.62|
|M_B4_equal|core_only|decode-kernel|3|11.93|9.90|1.195×|1.184–1.206×|0.33|
|M_B4_equal|core_only|decode-KDA-layer|3|435.51|392.68|1.101×|1.087–1.127×|5.85|
|M_B4_equal|core_only|e2e-decode|3|11691.51|10933.22|1.114×|1.006–1.220×|1520.83|
|M_B4_equal|core_only|e2e-total|3|21279.04|19951.98|1.084×|1.043–1.144×|1035.82|
|M_B4_equal|conv_only|prefill-kernel|3|18.04|16.94|1.037×|0.986–1.065×|1.30|
|M_B4_equal|conv_only|prefill-KDA-layer|3|466.66|275.26|1.744×|1.626–1.871×|22.34|
|M_B4_equal|conv_only|e2e-prefill|3|9386.38|6044.67|1.606×|1.521–1.753×|109.62|
|M_B4_equal|conv_only|decode-kernel|3|11.93|10.56|1.120×|1.071–1.160×|0.33|
|M_B4_equal|conv_only|decode-KDA-layer|3|435.51|376.43|1.153×|1.133–1.167×|5.85|
|M_B4_equal|conv_only|e2e-decode|3|11691.51|10352.57|1.073×|0.995–1.170×|1520.83|
|M_B4_equal|conv_only|e2e-total|3|21279.04|16296.17|1.252×|1.164–1.306×|1035.82|
|M_B4_equal|both|prefill-kernel|3|18.04|7.57|2.497×|2.317–2.732×|1.30|
|M_B4_equal|both|prefill-KDA-layer|3|466.66|266.18|1.815×|1.753–1.848×|22.34|
|M_B4_equal|both|e2e-prefill|3|9386.38|5486.75|1.690×|1.664–1.711×|109.62|
|M_B4_equal|both|decode-kernel|3|11.93|8.53|1.387×|1.342–1.444×|0.33|
|M_B4_equal|both|decode-KDA-layer|3|435.51|347.34|1.246×|1.229–1.257×|5.85|
|M_B4_equal|both|e2e-decode|3|11691.51|9811.18|1.144×|1.049–1.197×|1520.83|
|M_B4_equal|both|e2e-total|3|21279.04|15572.92|1.329×|1.243–1.380×|1035.82|
|M_B8_equal|core_only|prefill-kernel|3|37.54|18.88|2.224×|1.923–2.468×|5.57|
|M_B8_equal|core_only|prefill-KDA-layer|3|955.96|905.18|1.042×|0.989–1.083×|14.39|
|M_B8_equal|core_only|e2e-prefill|3|14320.61|14173.28|0.936×|0.845–1.040×|5197.40|
|M_B8_equal|core_only|decode-kernel|3|21.73|19.16|1.184×|1.134–1.285×|0.81|
|M_B8_equal|core_only|decode-KDA-layer|3|658.10|644.57|1.003×|0.988–1.021×|5.15|
|M_B8_equal|core_only|e2e-decode|3|17913.33|15848.37|1.180×|1.030–1.374×|8438.41|
|M_B8_equal|core_only|e2e-total|3|31699.10|30021.65|1.049×|1.012–1.103×|1539.67|
|M_B8_equal|conv_only|prefill-kernel|2|40.65|39.96|1.015×|0.905–1.138×|8.70|
|M_B8_equal|conv_only|prefill-KDA-layer|2|960.64|607.11|1.585×|1.500–1.675×|22.90|
|M_B8_equal|conv_only|e2e-prefill|2|14204.81|12719.51|1.103×|0.923–1.319×|5061.40|
|M_B8_equal|conv_only|decode-kernel|2|21.84|20.86|1.047×|1.045–1.048×|0.78|
|M_B8_equal|conv_only|decode-KDA-layer|2|659.19|621.07|1.061×|1.060–1.063×|10.84|
|M_B8_equal|conv_only|e2e-decode|2|16835.91|10604.57|1.581×|1.443–1.731×|6732.04|
|M_B8_equal|conv_only|e2e-total|2|31040.72|23324.08|1.331×|1.287–1.376×|2388.51|
|M_B8_equal|both|prefill-kernel|3|37.54|19.52|1.910×|1.636–2.242×|5.57|
|M_B8_equal|both|prefill-KDA-layer|3|955.96|560.08|1.687×|1.628–1.752×|14.39|
|M_B8_equal|both|e2e-prefill|3|14320.61|5900.95|2.081×|1.825–2.430×|5197.40|
|M_B8_equal|both|decode-kernel|3|21.73|16.73|1.308×|1.244–1.383×|0.81|
|M_B8_equal|both|decode-KDA-layer|3|658.10|594.74|1.059×|0.989–1.110×|5.15|
|M_B8_equal|both|e2e-decode|3|17913.33|17274.86|1.046×|0.921–1.166×|8438.41|
|M_B8_equal|both|e2e-total|3|31699.10|23175.82|1.337×|1.272–1.434×|1539.67|
|M_B4_ragged|core_only|prefill-kernel|3|20.40|7.09|2.617×|2.154–3.364×|1.54|
|M_B4_ragged|core_only|prefill-KDA-layer|3|427.61|411.09|1.080×|1.040–1.121×|43.29|
|M_B4_ragged|core_only|e2e-prefill|3|9364.28|8497.15|1.084×|1.026–1.163×|314.17|
|M_B4_ragged|core_only|decode-kernel|3|12.18|10.22|1.198×|1.159–1.228×|0.19|
|M_B4_ragged|core_only|decode-KDA-layer|3|439.49|419.35|1.047×|1.043–1.051×|18.87|
|M_B4_ragged|core_only|e2e-decode|3|11539.27|11137.46|1.021×|0.985–1.042×|243.98|
|M_B4_ragged|core_only|e2e-total|3|20827.16|20127.10|1.045×|1.035–1.050×|673.18|
|M_B4_ragged|conv_only|prefill-kernel|3|20.40|17.20|1.114×|1.018–1.331×|1.54|
|M_B4_ragged|conv_only|prefill-KDA-layer|3|427.61|269.88|1.645×|1.584–1.688×|43.29|
|M_B4_ragged|conv_only|e2e-prefill|3|9364.28|5627.33|1.654×|1.634–1.665×|314.17|
|M_B4_ragged|conv_only|decode-kernel|3|12.18|10.74|1.140×|1.108–1.178×|0.19|
|M_B4_ragged|conv_only|decode-KDA-layer|3|439.49|385.54|1.151×|1.136–1.160×|18.87|
|M_B4_ragged|conv_only|e2e-decode|3|11539.27|11023.50|1.044×|1.035–1.057×|243.98|
|M_B4_ragged|conv_only|e2e-total|3|20827.16|16650.84|1.239×|1.213–1.253×|673.18|
|M_B4_ragged|both|prefill-kernel|3|20.40|7.58|2.489×|2.193–3.037×|1.54|
|M_B4_ragged|both|prefill-KDA-layer|3|427.61|259.37|1.685×|1.598–1.783×|43.29|
|M_B4_ragged|both|e2e-prefill|3|9364.28|5777.23|1.594×|1.517–1.710×|314.17|
|M_B4_ragged|both|decode-kernel|3|12.18|8.74|1.406×|1.389–1.435×|0.19|
|M_B4_ragged|both|decode-KDA-layer|3|439.49|367.18|1.201×|1.195–1.211×|18.87|
|M_B4_ragged|both|e2e-decode|3|11539.27|9971.68|1.133×|1.085–1.168×|243.98|
|M_B4_ragged|both|e2e-total|3|20827.16|16145.45|1.290×|1.271–1.309×|673.18|

## Attribution controls

Actual forward geometry differs within baseline A/B in 0 case/process cells.
Actual forward geometry fails the A/B/candidate match in 1 case/process/variant cells out of 54.
Dispatch audit: every selected direct arm executes the direct short convolution once in each of 20 KDA layers per forward; no silent reference fallback.
- core_only: 24/57 output token sequences exactly match baseline.
- conv_only: 57/57 output token sequences exactly match baseline.
- both: 24/57 output token sequences exactly match baseline.

Separate stage-profile diagnosis; these clocks include instrumentation and are excluded from the seven main gains.

|Rep|Phase|Reference layer1 conv ms|Direct layer1 conv ms|Conv ratio|
|---:|---|---:|---:|---:|
|0|prefill|230.73|52.27|4.414×|
|0|decode|84.96|47.32|1.796×|
|1|prefill|248.96|51.81|4.805×|
|1|decode|89.95|49.19|1.829×|
|2|prefill|218.63|40.22|5.436×|
|2|decode|90.46|49.13|1.841×|

B4 prefill cost-model check. The profile-based prediction substitutes only convolution time; the final column is the separate unprofiled main campaign.

|Rep|Baseline conv share|Amdahl estimate|Profiled layer ratio|Unprofiled paired layer ratio|Geometry match|
|---:|---:|---:|---:|---:|---|
|0|51.5%|1.662×|1.591×|1.871×|True|
|1|51.6%|1.691×|1.661×|1.626×|True|
|2|51.2%|1.717×|1.735×|1.743×|True|

Batch kernel/layer clocks are cumulative across each offered cohort; E2E is the median request. Output or execution-geometry changes limit causal attribution of E2E differences.
