# Kimi Delta Attention on AMX CPUs

This archive contains the working ICML-format paper, implemented kernels, trained-image benchmark records, exact comparison memberships, and reproduction/provenance code. The primary study uses local heads 12/24/48/96 and balanced physical-core budgets 32/48/64/80/96. Historical 16-worker and loopback-TP experiments are supplemental and use a different affinity/runtime.

- [Paper PDF](paper/main.pdf) and [canonical LaTeX source](paper/main.source.tex)
- [Current model, design, results and reproduction](research/kda_system/OPTIMALITY.md)
- [Current raw windows](reports/kda_system/optimality/latency_windows.csv), [medians](reports/kda_system/optimality/latency_medians.csv), [summary](reports/kda_system/optimality/summary.json) and [new evidence audit](reports/kda_system/optimality/artifact_audit.json)
- [Historical result report](research/kda_system/REPORT.md)
- [Evaluation questions and baseline definitions](reports/kda_system/EVALUATION_GUIDE.md)
- [Every original latency window](reports/kda_system/primary_latency_windows.csv) and [process medians](reports/kda_system/primary_latency_medians.csv)
- [Per-process selected controls and latencies](reports/kda_system/system_evaluation_cells.csv)
- [96-core scaling diagnosis](reports/kda_system/scaling_diagnostic/RESULTS.md) and [latency revision](research/kda_system/LATENCY_REVISION.md)
- [Presentation revision](research/kda_system/PRESENTATION_REVISION.md)
- [Primary design](research/kda_system/BALANCED_DESIGN.md) and [reproduction guide](research/kda_system/BALANCED_REPRODUCE.md)
- [Literature position](research/kda_system/LITERATURE.md) and [claim ledger](reports/kda_system/claim_ledger.json)
- [Presentation audit](reports/kda_system/presentation_audit.json) and [completed-workspace audit](reports/kda_system/final_audit.json)

Current model-selected outgoing execution gives 1.484× GM over the 16-control CPU envelope (103/140 robust 1.30× cells). A stronger baseline with the same lean scratch and exhaustive 16-configuration tuning reduces GM to 1.159×, with 20/140 robust cells and 11 median regressions. H96 at 32 cores retains 1.450× GM. The new campaign includes 99 timing processes, 288,138 windows and 41,286 medians; calibration and evaluation are separate. Complete-core gains remain 1.002–1.131× and trained-layer ratios 0.906–1.072×. The model minimizes a finite calibrated objective, not global kernel latency. Complete-model quality, serving SLO and GPU/H20 comparison remain unmeasured.

Historical fixed Direct64 had 8/140 robust cells against materialized AMX and 2/140 against the original 13-control envelope. The older reports/exports below retain that campaign unchanged; the current paper declares the new 16-control and stronger generic-lean comparisons separately.

All execution belongs inside Docker. Verify an extracted package using `python research/kda_system/verify_package.py` inside the container. `PACKAGE_MANIFEST.json` lists payload hashes. Multi-GB trained weights/activation traces and compiled extensions are excluded, with pinned provenance and regeneration instructions included. The full workspace audit additionally checks these omitted regenerated inputs; archive payload verification does not require them.

The current manuscript is maintained in `paper/main.source.tex`, with `introduction.source.tex`, `abstract.source.tex` and `evaluation_results.source.tex` fragments. The opening now motivates AMX as added inference capacity alongside GPUs, explains the changed KDA preparation/parallelism costs, and develops the cost-model insight in continuous academic prose. This deployment motivation is distinct from the measured CPU kernel and layer results. `revise_balanced_manuscript.py` regenerates evidence fragments and figures from raw records, then renders `main.tex`. Historical drafts and one-time migration scripts are retained for provenance and are not the current writing/build entry points.


## GPU and AMX mechanism models

The current manuscript adds two structural execution models and their conditional representation/chunk decisions. Read `research/kda_system/MECHANISM_MODELS.md`, `paper/mechanism_model.source.tex` and `paper/mechanism_model_details.source.tex`. GPU parameters are symbolic and uncalibrated. CPU model checks and the new same-direction weighted-key control are in `reports/kda_system/mechanism_model/`, separate from primary benchmark claims. The new study has 15 processes and 8,100 timing windows; weighted-key fusion alone has a modest effect. These numbers describe the retained original campaign; the current paper separately declares CPU16 and the tuned generic-lean control.

To reproduce model accounting from packaged raw JSON, run `python research/kda_system/mechanism_model_analyze.py` inside Docker. To repeat the new control campaign with the original trained traces available, run `python research/kda_system/mechanism_model_run.py` inside Docker; it builds a separate extension and preserves the published kernel. The archive excludes trained traces and compiled extensions as before. Recompile with `python research/kda_system/build_mechanism_manuscript.py`; the current consistency/package workflow is `python research/kda_system/finalize_optimality.py` (the older mechanism-model finalizer is retained for history). The limited CPU calibration tests a fresh campaign on shared geometries, not unseen shapes or serving SLO.

## GPU / AMX design figure

The kernel design figure (Figure 2) uses original matrix/block artwork following the visual method of FSA Figure 1: colored source slices, operand dimensions, fragment transpose, canonical state tiles, and a physical BF16 row-pair inset. Text follows the numbered reverse scan (1), pair packing (2), and canonical accumulation (3). The GPU operands are a logical, untimed view; gate factorization/compiler fragment layout and required snapshots are omitted. The current AMX panel shows model-selected value rows, register-blocked Delta transpose, paired scan without the original full FP32 odd-row staging, and outgoing-specific scratch. Complete-core scratch and per-worker allocations remain. Regenerate inside Docker with `python research/kda_system/design_comparison_figure.py`; the normal renderer also runs it. PDF/SVG are in `paper/generated/kernel_design_comparison.*`; PNG, source/style hashes and the packing contract are in `reports/kda_system/design_comparison/`. Removed full FP32 copies and the state transpose pair are relative to the materialized CPU control.

## GPU / CPU architecture background

Figure 1 on page 2 contrasts replicated GPU SMs with replicated CPU cores. Scalar, SIMD and AMX are nested in the expanded CPU core; vectors, tile registers and matrix products show operand and execution shapes. The highlighted cached BF16 store/tile-load path explains the current CPU software packing boundary. The drawing is schematic and makes no capacity, bandwidth, area or compute-parity inference. BF16 AMX products use FP32 accumulation; the 8 KiB tile bank and 512-bit AVX-512 vectors follow the cited architecture references.

Regenerate inside Docker with `python research/kda_system/background_architecture_figure.py`, also run by the canonical renderer. Vector PDF/SVG are in `paper/generated/background_architecture.*`; PNG and source/output hash receipts are in `reports/kda_system/background_architecture/`. NVIDIA programming-model text and the Intel AMX manual support the hardware labels. Normal manuscript rebuilding uses cached sources without network requests. The Chinese reading guide is `research/kda_system/BACKGROUND_FIGURE_GUIDE.md`.

## Model-guided optimization and exhaustive configuration evidence

The current paper evaluates a separate optimized extension. Read `research/kda_system/OPTIMALITY.md`, `paper/optimality_details.source.tex` and `reports/kda_system/optimality/summary.json`. The original source/binary and primary data are preserved; the old headline counts above describe the historical campaign. New controls include the previous Direct variants and capped BF16 strategies, giving an explicitly declared 16-control trained-image envelope. Calibration precedes evaluation; measured grid minima are evaluation oracles, never deployed choices. Configuration selection is outside the kernel timing boundary.

Build with `python research/kda_system/build_optimality.py`, validate with `optimality_validate.py`, then run `optimality_run.py`, `optimality_supplement_run.py`, `optimality_layer_run.py`, and `optimality_lean_run.py` sequentially inside Docker. `optimality_serving_check.py` checks the optimized core through the installed process-local SGLang wrapper without changing the existing serving container. `optimality_analyze.py` audits and exports every new window/median; `optimality_figures.py` renders plots, macro values and tables. Plans, all 16 chunk/value-row configurations, full mechanism factorials, policy predictions/regret, complete-core/layer records and source hashes are under `reports/kda_system/optimality/`.
