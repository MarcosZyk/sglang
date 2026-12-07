# Kimi-K3 layer0 with common direct short convolution

Both KDA core arms use the same trained FP32-weight W4 direct convolution. The selected three fresh Docker processes per case pass the predeclared 5% full-layer A/A gate and the saved normalized-RMS oracle checks. The replayed decode case uses the layer harness's prefill-style convolution; no K3 serving result is inferred.

|Metric|Ratio|
|---|---:|
|prefill-kernel|3.166×|
|prefill-KDA-layer|1.037×|
|e2e-prefill|N/A|
|decode-kernel|1.164×|
|decode-KDA-layer|1.003×|
|e2e-decode|N/A|
|e2e-total|N/A|

|Case|Accepted reps|Port layer ms|AMX layer ms|Layer gain (range)|Port core ms|AMX core ms|Core gain (range)|
|---|---|---:|---:|---:|---:|---:|---:|
|chat_square|[0, 1, 2]|156.208|149.524|1.056× (1.045–1.063)|4.652|1.333|3.520× (3.470–3.615)|
|large_observation|[0, 1, 2]|778.236|745.377|1.023× (1.006–1.045)|12.053|4.330|2.687× (2.507–2.831)|
|ragged_batch|[0, 1, 2]|355.245|342.723|1.031× (1.019–1.038)|11.606|3.426|3.355× (3.292–3.388)|
|replayed_decode_b4|[0, 1, 2]|14.981|14.923|1.003× (0.998–1.008)|0.315|0.283|1.164× (1.091–1.217)|

Rejected A/A repetitions remain in the worker JSON files.
