# Completed v10: actual softplus KDA status

Completed24 cohorts/60 requests, four arms and three temporal rounds in one loaded A3B model. All100 separate numerical calls match output, FP32 state and input bytes; generated IDs and actual execution geometry match. The actual softplus branch was verified before main timing. Frozen hashes, all15,600 main call clocks/780 forwards, strict IPC restoration and final guard release pass.

|Case|Combined prefill wrapper|Combined decode core|Combined decode wrapper|Recorded E2E|
|---|---:|---:|---:|---:|
|M_B1|3.525x|1.742x|1.223x|1.137x|
|M_B4_ragged|2.516x|1.074x|0.989x|1.051x|

The wrapper directly includes gate/metadata preparation, KDA numerical core and return/lifetime. It is distinct from the full attention layer. Ratios use matched A/A midpoints, then geometric means over three temporal rounds. Raw milliseconds and all per-round directions remain in latency_contrasts.csv.

The isolated caller/core contribution compares flow with materialization, holding preparation fixed: B1 decode core1.666x and wrapper1.264x. Raw-storage reuse is strongly effective for long prefill, while materialization alone gives B1 decode wrapper0.968x. The evidence supports phase-specific preparation rather than applying it indiscriminately.

Whole-model speedup requires additional attribution. In B1 decode, materialization alone slows the timed KDA wrapper in all rounds yet the complete-model phase becomes much faster in rounds1/2. The direct decomposition records that those model gains are outside the wrapper. It neither credits them to the KDA core nor identifies their allocator/cache/frequency cause. Cross-process confirmation and a focused profile of intervening model stages are the next checks.

The source drafts for introduction/background/design are in paper/revision_20261110_flow. The existing paper/main.pdf has not yet incorporated these new model results. The old analyzer's safe-gate wording is superseded here: this model experiment uses the actual unbounded softplus gate.

|B1 materialization-only decode round|Model time saved ms|Wrapper time saved ms|Outside-wrapper time saved ms|A/A model difference ms|
|---:|---:|---:|---:|---:|
|0|-447.984|-6.336|-441.648|916.933|
|1|838.269|-5.189|843.458|95.474|
|2|799.752|-4.148|803.900|4.861|
