# Reproduce the primary balanced-core revision

Use fresh artifact copies for reproduction. Runners overwrite their phase's raw results; preserve the published archive and this original workspace. All commands below execute project code in Docker. Host CPU isolation/online/frequency settings and the serving container are unchanged.

The measured image is docker.m.daocloud.io/lmsysorg/sglang@sha256:4e5c413ed9a31f38f74e18aa9b645d65a0b0a023d42f63edb4e2b412ea1a230f, local image config ID sha256:55ab0436018653d05d075454b1aa6fba6272873a44360448e55f61d93c427256. The current research container uses cpuset8-39,48-79,88-119, memory64GiB and shm2GiB. Physical domains are user supplied; the host exposes one OS NUMA node. Explicit worker binding is verified by `balanced_affinity.py`.

There are two reproduction lanes because historical activation capture/results and the new matched benchmarks use different affinity/runtime. `--phase all` now rejects a mixed one-container run. This prevents accidentally running old hard-coded CPU selections against the new cpuset.

For a fresh artifact copy mounted at `/workspace`, use an **asset-capture container with cpuset32-95** to bootstrap, build, and regenerate the frozen image traces:

```sh
docker exec -w /workspace amx-kda-assets bash research/kda_system/bootstrap.sh
docker exec -w /workspace amx-kda-assets python research/kda_system/verify_package.py
docker exec -w /workspace amx-kda-assets python research/kda_system/reproduce.py --phase correctness
docker exec -w /workspace amx-kda-assets python research/kda_system/reproduce.py --phase assets
```

The assets phase performs trained vision/projector capture under the original16-worker runtime; it is untimed input/oracle generation, not a primary16-core benchmark. The archive omits multi-GB weights, generated activations and compiled extensions, and includes their pinned source/provenance and regeneration scripts. Optional historical `benchmarks` and `tp` phases also require this original affinity. Their raw results are already included; they are supplemental.

Use a **separate balanced container with cpuset8-39,48-79,88-119**, the same image/memory settings and the same work copy, to run the primary phases sequentially. In the original workspace this is `amx-explore`:

```sh
docker exec -w /workspace amx-explore python research/kda_system/reproduce.py --phase balanced
docker exec -w /workspace amx-explore python research/kda_system/reproduce.py --phase layers
docker exec -w /workspace amx-explore python research/kda_system/reproduce.py --phase followup
docker exec -w /workspace amx-explore python research/kda_system/reproduce.py --phase report
docker exec -w /workspace amx-explore python research/kda_system/balanced_audit.py
docker exec -w /workspace amx-explore python research/kda_system/final_audit.py
docker exec -w /workspace amx-explore python research/kda_system/package_artifact.py
```

The balanced phase builds the worker probe and runs30 processes: five physical-core budgets, three process repetitions and two ISA modes. Each process includes all four head counts and all eight workloads. The layer phase selectively downloads missing genuine trained layer0 tensors, captures three new image feature streams, validates full-layer semantics against pinned upstream methods/independent FP64 recurrence, and runs15 full-layer benchmark processes with four workloads. The balanced/layer subprocesses uniformly clear LD_PRELOAD and configure explicit balanced OpenMP placement before importing PyTorch. Each variant has seven randomized windows, untimed reset and a pre-timing numerical check. Core/matrix benchmarks and complete-layer validation run sequentially.

The followup phase reproduces the separately classified posthoc four-image-request complete-layer transfer check: five core budgets and three processes each, with the published candidate unchanged. It then runs two single-process layer phase diagnostics at32/96 workers. This adds15 transfer benchmark processes, separately from the original45 primary benchmark processes. Three additional C64 complete-layer repetitions on the winning H96/32-worker workload compare direct and materialized C64 with the same chunk, distinguishing the C64 stage headline from the integrated C32 policy. There are63 new benchmark processes total, plus two single-process phase diagnostics.

The report phase regenerates both historical supplemental and primary summaries, figures and the manuscript from raw records. **The canonical manuscript is now `paper/main.source.tex`**, with prose templates `paper/abstract.source.tex` and `paper/evaluation_results.source.tex`. `revise_balanced_manuscript.py` runs `system_evaluation.py` to regenerate plots, named comparison sets, numeric fragments and the evaluation reading guide, then copies the canonical source to `paper/main.tex`. It does not restore prose from historical drafts. Do not rerun the one-time migration/polish scripts when editing the current manuscript. `--list` prints phase commands. The final audit additionally checks historical payload consistency; a fresh full audit needs the omitted historical weights/traces/binaries regenerated, even when their benchmark raw results are preserved.

For a writing/figure-only rebuild with the existing raw records, run `finish_balanced_paper.py`, then `presentation_audit.py` and `final_audit.py` inside the balanced container. No model download or benchmark rerun is needed. The guide is `reports/kda_system/EVALUATION_GUIDE.md`; exact per-process selected baselines are in `system_evaluation_cells.csv`, and figure inputs/comparison memberships are in `system_evaluation.json`. Absolute latency is now the primary evaluation quantity. `primary_latency_windows.csv` exports all 73,227 original windows; `primary_latency_medians.csv` exports all 10,461 original process medians. `latency_audit.py` checks every CSV value against the original JSON. The main core/layer tables show measured milliseconds, while speedup summaries remain separately defined.

A new **posthoc scaling diagnosis** runs 30 additional processes over B1/T1024 and B4/T256-each, H24/H96, all five core budgets and two ISAs. To rerun it in a fresh balanced work copy after regenerating native traces and the published kernel, run `docker exec -w /workspace amx-explore python research/kda_system/reproduce.py --phase diagnosis`. It builds a separate instrumented fork and preserves the primary source/binary and raw timing files. The report phase regenerates its summary from existing results and does not rerun the diagnosis. See [LATENCY_REVISION.md](LATENCY_REVISION.md) and `reports/kda_system/scaling_diagnostic/{plan,manifest,summary,audit}.json`. The primary and posthoc observations must not be pooled as repetitions of the same trial.

New report files are `head_shape/{plan,manifest,RESULTS}.json/md`, `complete_layer/{weights,capture,validation,plan,manifest}.json`, `balanced_summary.json`, and `balanced_audit.json` under `reports/kda_system`. The manuscript is `paper/main.pdf`. No single-layer timing is multiplied into a whole-model latency or divided by a TP width to claim an SLO.
