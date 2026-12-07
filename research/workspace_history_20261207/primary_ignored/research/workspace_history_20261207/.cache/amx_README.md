# KDA on AMX CPUs

This workspace studies why Kimi Delta Attention (KDA) needs a careful redesign for AMX CPUs. The research starts with a faithful CPU port of the pinned SGLang GPU dataflow, measures where that port spends time, connects each cost to a CPU hardware interface, and tests whether the redesign improves both the KDA operator and model inference.

## Research path

1. **Correct port.** Preserve the GPU path's KDA equations, branches, precision boundaries, state mutation and extend/decode semantics while replacing GPU-only primitives with ordinary CPU primitives. Portability repairs are shared by both comparison arms.
2. **Profile and attribute.** Measure complete-call and phase latency, intermediate sizes, worker placement and scheduling. Treat cache traffic, contention and hardware utilization as hypotheses until directly measured or isolated by controls.
3. **Redesign for AMX.** Derive interventions from BF16 tile operand preparation, SIMD registers, private caches and independent request/head state ownership. Use a cost model to predict useful chunk sizes and resource regimes before comparing variants.
4. **Evaluate transfer.** Compare against the default and parameter-tuned CPU ports, same-AMX controls and relevant ISA alternatives. Lead performance results with the seven metrics in [the reporting contract](research/kda_system/METRIC_CONTRACT.md), from phase kernel through complete layer to E2E. Keep TTFT, TPOT, numerical behavior and hardware controls as supporting evidence.

The [active KDA guide](research/kda_system/README.md) maps each stage to source, models, profiles and raw evidence. The current manuscript is maintained in [paper/main.source.tex](paper/main.source.tex), with a rendered [working PDF](paper/main.pdf).

## Evidence status, 26 November 2026

| Boundary | Recorded result | Limit |
| --- | --- | --- |
| Complete KDA prefill, Kimi Linear A3B, H32/D128, 64 physical cores | The 16 November paper reports 1.43–2.77× over the parameter-tuned GPU-flow CPU port across five ServeGen-derived geometries; geometric mean 2.11×. | This is a complete KDA operator comparison on the same AMX machine, not a full-model result or a GPU speedup. |
| Trained K3 dense decoder layer0 | The final AMX KDA core is 2.707–3.444× faster on three prefill cases than the tuned GPU-flow CPU port; the complete layer is 1.011–1.035× faster. Decode core/layer are 1.128× / 1.002×. | These are matched single-layer clocks, not full K3 serving. |
| A3B SGLang serving, 26 November | The 54-cohort, 18-pair final-AMX comparison gives selected-layer prefill kernel 2.0693×, complete prefill layer 1.0056× and request E2E total 1.0271×. The [seven-metric review](reports/kda_system/serving_layer_ablation_20261126/seven_metric_review_20261126/REPORT.md) reports both phases and every workload. | Only 24/57 baseline-versus-AMX output sequences match exactly; the B8 E2E result varies across processes. Do not attribute all E2E change to the KDA core. |

The [paper evaluation table](paper/generated/parameter_prefill_table.tex), [balanced K3 report](research/kda_system/REPORT.md), [seven-metric A3B review](reports/kda_system/serving_layer_ablation_20261126/seven_metric_review_20261126/REPORT.md) and [ServeGen comparison](reports/kda_system/servegen_minimal_v2_20261110/COMPARISON.md) use different timed boundaries and denominators. Use the reporting contract and preserve those labels when quoting a result.

## Workspace and execution

- [research/kda_system](research/kda_system/README.md): active KDA code, port contracts, models and experiment instructions.
- [reports/kda_system](reports/kda_system/EVALUATION_GUIDE.md): raw measurements, comparison memberships, audits and generated figures.
- [paper](paper/main.source.tex): current manuscript source; generated files and PDF are derived artifacts.
- [compose.yaml](compose.yaml): the initial SGLang serving environment.
- [archive](archive/2026-11-26-kda-doc-focus/README.md): earlier broad AMX/VLM exploration and pre-curation documentation.

Follow [AGENTS.md](AGENTS.md): run project programs, builds, validation and benchmarks inside Docker. On this server the account uses sudo -n docker. The project is mounted at /workspace in the existing research containers. Inspect their state and image identity before use. Reproduction scripts can overwrite their own report paths, so use a fresh work copy or a new cohort and preserve the published raw records. CPU affinity does not reserve host cores.
