"""Render the warmed KDA-core manuscript with common efficient convolution."""
from pathlib import Path
import datetime
import hashlib
import json
import math
import shutil
import statistics

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
CODE = ROOT / "research/kda_system/short_conv_support_20261127"
PAPER = ROOT / "paper"
GENERATED = PAPER / "generated"
SERVE_DIR = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
K3_DIR = ROOT / "reports/kda_system/short_conv_support_20261127/k3_common_conv_layer"
SERVE_PATH = SERVE_DIR / "seven_metrics.json"
K3_PATH = K3_DIR / "summary.json"
serve = json.loads(SERVE_PATH.read_text())
k3 = json.loads(K3_PATH.read_text())
assert serve["complete"] and k3["complete"]
assert serve["metric_order"] == ["prefill-kernel", "prefill-KDA-layer", "e2e-prefill",
                                  "decode-kernel", "decode-KDA-layer", "e2e-decode", "e2e-total"]
assert len(serve["cases"]) == 6 and serve["processes"] == 3 and serve["cohorts"] == 54
assert serve["shape_warmups"] == {"count": 54, "output_tokens": 8}
assert k3["revision"] == "f831ab66814297da540d832a5235f8e904f29d06"
assert serve["model_revision"] == "e1df551a447157d4658b573f9a695d57658590e9"

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def gm(values):
    values = list(values)
    assert values and all(math.isfinite(x) and x > 0 for x in values)
    return math.exp(statistics.mean(math.log(x) for x in values))

def macro(name, value):
    return rf"\newcommand{{\{name}}}{{{value}}}"

def tex(name, lines):
    path = GENERATED / name
    path.write_text("\n".join(lines) + "\n")
    return str(path.relative_to(ROOT))

METRICS = serve["metric_order"]
CASE_NAMES = {
    "S_B1": "S/B1", "M_B1": "M/B1", "L_B1": "L/B1",
    "M_B4_equal": "M/B4 equal", "M_B8_equal": "M/B8 equal",
    "M_B4_ragged": "M/B4 ragged",
}
K3_NAMES = {
    "chat_square": "Chat", "large_observation": "Long observation",
    "ragged_batch": "Ragged batch", "replayed_decode_b4": "Replay decode B4",
}
valid_cells = serve["matched_counts"]["core_only"]
primary_cases = serve["complete_cases"]["core_only"]
primary_case_count = len(primary_cases)
match = primary_case_count * serve["processes"]
cells = len(serve["pairs"])
assert 0 < match <= valid_cells <= cells == 18
ratios = serve["complete_case_paired_gm"]["core_only"]
observed = serve["all_observed_paired_gm"]["core_only"]
same, total = serve["output_matches"]["core_only"]
baseline_same = serve["baseline_output_matches"]["identical"]
baseline_total = serve["baseline_output_matches"]["total"]
assert total == baseline_total == 57
prefill_cost = [row for row in serve["cost_model"] if row["phase"] == "prefill"]
assert len(prefill_cost) == 3 and all(row["valid_pair"] for row in prefill_cost)
aa = serve["aa_sensitivity"]["core_only"]
assert all(aa[name]["total_cells"] == match for name in METRICS)
k3m = k3["seven_metrics"]
macros = [
    macro("CommonKThreeLayerGM", f'{k3m["prefill-KDA-layer"]:.3f}'),
    macro("CommonKThreeCoreGM", f'{k3m["prefill-kernel"]:.3f}'),
    macro("CommonServingPrefillKernelGM", f'{ratios["prefill-kernel"]:.3f}'),
    macro("CommonServingPrefillLayerGM", f'{ratios["prefill-KDA-layer"]:.3f}'),
    macro("CommonServingDecodeKernelGM", f'{ratios["decode-kernel"]:.3f}'),
    macro("CommonServingDecodeLayerGM", f'{ratios["decode-KDA-layer"]:.3f}'),
    macro("CommonServingEndToEndTotalGM", f'{ratios["e2e-total"]:.3f}'),
    macro("CommonServingAsServedEndToEndTotalGM", f'{observed["e2e-total"]:.3f}'),
    macro("CommonServingMatched", str(match)),
    macro("CommonServingCells", str(cells)),
    macro("CommonServingCompleteCases", str(primary_case_count)),
    macro("CommonServingAllValidCells", str(valid_cells)),
    macro("CommonServingSameOutputs", str(same)),
    macro("CommonServingTotalOutputs", str(total)),
    macro("CommonServingBaselineSameOutputs", str(baseline_same)),
    macro("CommonServingBaselineTotalOutputs", str(baseline_total)),
    macro("CommonPrefillCoreShareMin", f'{100*min(row["baseline_core_fraction"] for row in prefill_cost):.1f}'),
    macro("CommonPrefillCoreShareMax", f'{100*max(row["baseline_core_fraction"] for row in prefill_cost):.1f}'),
    macro("CommonPrefillAmdahlMin", f'{min(row["amdahl_layer_gain"] for row in prefill_cost):.3f}'),
    macro("CommonPrefillAmdahlMax", f'{max(row["amdahl_layer_gain"] for row in prefill_cost):.3f}'),
    macro("CommonPrefillLayerAAFiltered", f'{aa["prefill-KDA-layer"]["paired_gm"]:.3f}'),
    macro("CommonPrefillLayerAAN", str(aa["prefill-KDA-layer"]["qualifying_cells"])),
    macro("CommonDecodeKernelAAFiltered", f'{aa["decode-kernel"]["paired_gm"]:.3f}'),
    macro("CommonDecodeKernelAAN", str(aa["decode-kernel"]["qualifying_cells"])),
]
macros_path = tex("common_conv_20261127_macros.tex", macros)

k3lines = [
    r"\begin{table*}[t]",
    r"\centering\small",
    r"\setlength{\tabcolsep}{5pt}",
    r"\caption{Trained Kimi-K3 dense decoder layer 0 with identical non-core operations in both arms. Each ratio is the geometric mean of three paired fresh-process comparisons passing the 5\% full-layer A/A gate. The B4 one-token replay is a layer harness run, not full-model serving.}",
    r"\label{tab:common-k3-layer}",
    r"\begin{tabular}{@{}lrrrrrr@{}}",
    r"\toprule",
    r"Case & Port layer ms & AMX layer ms & Layer ratio & Port core ms & AMX core ms & Core ratio \\",
    r"\midrule",
]
for name in ("chat_square", "large_observation", "ragged_batch", "replayed_decode_b4"):
    row = k3["cases"][name]["metrics"]
    layer, core = row["layer_ms"], row["core_ms"]
    k3lines.append(
        f'{K3_NAMES[name]} & {layer["baseline_median_ms"]:.3f} & {layer["candidate_median_ms"]:.3f} & '
        f'{layer["paired_gm"]:.3f} & {core["baseline_median_ms"]:.3f} & '
        f'{core["candidate_median_ms"]:.3f} & {core["paired_gm"]:.3f} ' + r"\\"
    )
k3lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
k3_path = tex("common_conv_20261127_k3.tex", k3lines)

serve_lines = [
    r"\begin{table*}[t]",
    r"\centering\scriptsize",
    r"\setlength{\tabcolsep}{3pt}",
    (r"\caption{Seven metrics for A3B decoder layer 1 and complete serving on the same six frozen workloads and three independent model loads. "
     rf"The two KDA cores share all surrounding model operations. The overall paired port/AMX geometric mean uses {primary_case_count}/6 complete cases ({match}/{cells} case/load cells) passing actual-geometry and reference-output controls; "
     rf"{valid_cells}/{cells} cells pass individually. The six-case matrix GM is omitted when any case is incomplete. Kernel and layer clocks sum actual forwards in that phase; "
     r"E2E uses the median request in each cohort. These ratios should not be multiplied across columns.}"),
    r"\label{tab:common-a3b-seven}",
    r"\resizebox{\textwidth}{!}{%",
    r"\begin{tabular}{@{}lrrrrrrr@{}}",
    r"\toprule",
    r"Case & prefill-kernel & prefill-KDA-layer & e2e-prefill & decode-kernel & decode-KDA-layer & e2e-decode & e2e-total \\",
    r"\midrule",
]
serve_lines.append("Complete cases " + " & ".join(f"{ratios[m]:.3f}" for m in METRICS) + r" \\")
for cid in serve["cases"]:
    entries = {row["metric"]: row for row in serve["case_rows"] if row["case"] == cid and row["variant"] == "core_only"}
    n = entries[METRICS[0]]["processes"] if entries else 0
    values = [f'{entries[m]["paired_gm"]:.3f}' if m in entries else "--" for m in METRICS]
    serve_lines.append(f'{CASE_NAMES[cid]} ({n}/3) & ' + " & ".join(values) + r" \\")
serve_lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
serve_path = tex("common_conv_20261127_a3b.tex", serve_lines)

appendix = [
    r"\begin{table}[ht]",
    r"\centering\scriptsize",
    r"\setlength{\tabcolsep}{4pt}",
    r"\caption{A3B matched-case absolute clocks and process ranges. Baseline and AMX milliseconds are separate cross-process medians; their quotient need not equal the paired geometric mean. A/A columns show median absolute and maximum relative reference-arm separation.}",
    r"\label{tab:common-a3b-absolute}",
    r"\begin{tabular}{@{}llrrrrrr@{}}",
    r"\toprule",
    r"Case & Metric & $n$ & Port ms & AMX ms & Paired range & A/A ms & A/A max \% \\",
    r"\midrule",
]
for cid in serve["cases"]:
    for metric in METRICS:
        row = next((x for x in serve["case_rows"] if x["case"] == cid and x["variant"] == "core_only" and x["metric"] == metric), None)
        if row is None:
            appendix.append(f"{CASE_NAMES[cid]} & {metric} & 0 & -- & -- & -- & -- & -- " + r"\\")
        else:
            appendix.append(
                f'{CASE_NAMES[cid]} & {metric} & {row["processes"]} & '
                f'{row["baseline_median_ms"]:.2f} & {row["candidate_median_ms"]:.2f} & '
                f'{row["gain_min"]:.3f}--{row["gain_max"]:.3f} & {row["AA_diff_median_ms"]:.2f} & '
                f'{row["AA_max_rel_pct"]:.1f} ' + r"\\"
            )
    appendix.append(r"\midrule")
appendix[-1] = r"\bottomrule"
appendix += [r"\end{tabular}", r"\end{table}"]
appendix += [
    r"\begin{table}[ht]", r"\centering\scriptsize",
    r"\setlength{\tabcolsep}{4pt}",
    r"\caption{As-served A3B request-level E2E across all three model loads per case, including any scheduler geometry changes. These ratios are descriptive observations.}",
    r"\label{tab:common-a3b-as-served}",
    r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
    r"Case & Metric & Port ms & AMX ms & Paired GM & Range & A/A max \% \\",
    r"\midrule",
]
for cid in serve["cases"]:
    for metric in ("e2e-prefill", "e2e-decode", "e2e-total"):
        row = next(x for x in serve["case_rows_all"]
                   if x["case"] == cid and x["variant"] == "core_only" and x["metric"] == metric)
        appendix.append(
            f'{CASE_NAMES[cid]} & {metric} & {row["baseline_median_ms"]:.2f} & '
            f'{row["candidate_median_ms"]:.2f} & {row["paired_gm"]:.3f} & '
            f'{row["gain_min"]:.3f}--{row["gain_max"]:.3f} & '
            f'{row["AA_max_rel_pct"]:.1f} ' + r"\\"
        )
    appendix.append(r"\midrule")
appendix[-1] = r"\bottomrule"
appendix += [r"\end{tabular}", r"\end{table}"]
appendix += [
    r"\begin{table}[ht]", r"\centering\small",
    r"\caption{Post-analysis A/A sensitivity on the complete-case matrix. Each metric retains only cells whose two identical references differ by at most 5\% of their mean. Cell counts vary by metric, so these are descriptive screens rather than replacement balanced matrix estimates.}",
    r"\label{tab:common-aa-sensitivity}",
    r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
    r"Metric & Primary GM & A/A $\leq 5\%$ GM & Cells \\",
    r"\midrule",
]
for metric in METRICS:
    item = aa[metric]
    appendix.append(
        f'{metric} & {ratios[metric]:.3f} & {item["paired_gm"]:.3f} & '
        f'{item["qualifying_cells"]}/{item["total_cells"]} ' + r"\\"
    )
appendix += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
if serve["cost_model"]:
    appendix += [
        r"\begin{table}[ht]", r"\centering\small",
        r"\caption{Separately instrumented B4 decoder layer-1 core share and first-order layer estimate. The main seven metrics use unprofiled cohorts.}",
        r"\label{tab:common-core-share}",
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"Load/phase & Core share & Core ratio & Amdahl layer & Main layer ratio \\",
        r"\midrule",
    ]
    for row in serve["cost_model"]:
        appendix.append(
            f'{row["rep"]}/{row["phase"]} & {100*row["baseline_core_fraction"]:.1f}\\% & '
            f'{row["core_ratio"]:.3f} & {row["amdahl_layer_gain"]:.3f} & '
            f'{row["unprofiled_paired_layer_gain"]:.3f} ' + r"\\"
        )
    appendix += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
appendix_path = tex("common_conv_20261127_appendix.tex", appendix)

original_eval = (CODE / "original_serving_layer_ablation_20261126.source.tex").read_text()
prefix = original_eval.split(r"\subsection{Propagation to a trained Kimi-K3 decoder layer}")[0]
assert r"\subsection{Complete-call ablation identifies the major contribution}" in prefix
eval_source = prefix + r"""
\subsection{Propagation to a trained Kimi-K3 decoder layer}
\label{sec:final-k3-layer}
\input{generated/common_conv_20261127_k3}
The final AMX recurrence has a \CommonKThreeCoreGM{}$\times$ paired prefill-core gain and a \CommonKThreeLayerGM{}$\times$ complete-layer gain across the three prefill geometries. Both arms execute the same trained operations outside the recurrence. The one-token B4 replay also uses the same layer implementation in both arms; its core and layer ratios are reported in \cref{tab:common-k3-layer}. These layer clocks include projections, normalization, output processing, and the dense MLP. Full Kimi-K3 serving is not measured.

\subsection{Complete A3B serving and its first KDA layer}
\label{sec:final-a3b-serving}
\input{generated/common_conv_20261127_a3b}
The A3B experiment holds the surrounding model path fixed and changes only the recurrence core. The seven metrics in \cref{tab:common-a3b-seven} are ordered from local prefill through complete decode and E2E. On \CommonServingCompleteCases{}/6 complete cases (\CommonServingMatched{}/\CommonServingCells{} case/load cells), prefill-core and complete prefill-layer ratios are \CommonServingPrefillKernelGM{}$\times$ and \CommonServingPrefillLayerGM{}$\times$. Decode-core and complete decode-layer ratios are \CommonServingDecodeKernelGM{}$\times$ and \CommonServingDecodeLayerGM{}$\times$. The complete-case e2e-total ratio is \CommonServingEndToEndTotalGM{}$\times$; all-cell as-served e2e-total, including scheduling changes, is \CommonServingAsServedEndToEndTotalGM{}$\times$. A separate B4 stage diagnosis puts the recurrence at \CommonPrefillCoreShareMin{}--\CommonPrefillCoreShareMax{}\% of the prefill layer; substituting the measured core change alone predicts only \CommonPrefillAmdahlMin{}--\CommonPrefillAmdahlMax{}$\times$ for that layer. Observed layer ratios may also include non-core path changes or run variability and cannot be assigned solely to direct core savings. A post-analysis 5\% A/A sensitivity screen changes the prefill-layer ratio to \CommonPrefillLayerAAFiltered{}$\times$ on \CommonPrefillLayerAAN{}/\CommonServingMatched{} cells and the decode-core ratio to \CommonDecodeKernelAAFiltered{}$\times$ on \CommonDecodeKernelAAN{}/\CommonServingMatched{} cells; this screen is not a balanced replacement for the primary table (\cref{tab:common-aa-sensitivity}). The local and request clocks have different aggregation boundaries, so the system ratio is an observation rather than a direct arithmetic attribution to the recurrence.

The two identical reference arms agree on actual forward geometry in """ + str(cells - len(serve["baseline_geometry_mismatches"])) + r"""/""" + str(cells) + r""" cells. Candidate and reference geometry agree in \CommonServingAllValidCells{}/\CommonServingCells{} cells. Reference A/B output IDs agree in \CommonServingBaselineSameOutputs{}/\CommonServingBaselineTotalOutputs{} requests; the AMX arm agrees with reference A in \CommonServingSameOutputs{}/\CommonServingTotalOutputs{} requests. Generated-path changes can alter later MoE routing and serving time. The per-case process ranges, A/A controls, and raw clocks remain in the artifact.
"""
(PAPER / "common_conv_20261127.source.tex").write_text(eval_source)
original_appendix = (CODE / "original_serving_layer_ablation_20261126_appendix.source.tex").read_text()
appendix_prefix = original_appendix.split("Kimi-K3 layer 0 uses")[0]
assert "The complete-call ablation retains M/B1" in appendix_prefix
selection = "; ".join(
    f'{K3_NAMES[name]} {k3["cases"][name]["accepted_reps"]}'
    for name in ("chat_square", "large_observation", "ragged_batch", "replayed_decode_b4")
)
appendix_source = appendix_prefix + r"""The trained Kimi-K3 layer replay uses four preserved image-derived hidden-input cases and the independently validated recurrence oracle. Both core arms execute identical trained operations outside the recurrence. Three A/A-qualified fresh processes per case are selected with a predeclared 5\% full-layer A/A gate; rejected repetitions remain in the artifact. The accepted process IDs are: """ + selection + r""". Its one-token B4 replay invokes the layer harness rather than complete-model serving.

The A3B plan freezes the original six ServeGen-derived input geometries, request IDs, and 128 generated tokens per timed request. Before each timed case triplet, every arm runs an untimed same-shape eight-token warmup, recorded separately. Three independent model loads execute reference A, final AMX, and reference B in balanced order. The selected decoder layer is index 1. Kernel and layer clocks sum every actual forward in the relevant phase. For each request cohort, e2e-prefill is time to first token, e2e-decode is time from first token to completion, and e2e-total is their sum for the cohort's median request. At batch size greater than one, the cumulative layer clock and median-request E2E have different denominators. Actual forward geometry and reference A/B output agreement are checked before local ratios are admitted. Cells failing either gate remain in the artifact and in the descriptive as-served E2E analysis. A complete six-case geometric mean is reported only if every case has all three valid model loads. A separate instrumented B4 diagnosis provides core-share context and is excluded from the main gains.

\input{generated/common_conv_20261127_appendix}
The image, SGLang source, model revisions, compiler receipts, plugin hashes, raw request clocks, output IDs, source analysis, and rejected geometry cells are recorded under \nolinkurl{reports/kda_system/short_conv_support_20261127/}. No complete Kimi-K3 inference was run.
"""
(PAPER / "common_conv_20261127_appendix.source.tex").write_text(appendix_source)

main_template = (CODE / "paper_main_no_conv.source.tex").read_text()
main = main_template.replace(r"\input{generated/serving_layer_ablation_20261126_macros}",
                             r"\input{generated/common_conv_20261127_macros}")
main = main.replace(r"\input{serving_layer_ablation_20261126.source}",
                    r"\input{common_conv_20261127.source}")
main = main.replace(r"\input{serving_layer_ablation_20261126_appendix.source}",
                    r"\input{common_conv_20261127_appendix.source}")
main = main.replace(r"\NewKThreeLayerGM", r"\CommonKThreeLayerGM")
main = main.replace(r"\NewKThreeCoreGM", r"\CommonKThreeCoreGM")
main = main.replace(r"\NewServingEndToEndGM", r"\CommonServingEndToEndTotalGM")
assert "ShortConv" not in main and "short_conv_20261127.source" not in main
assert r"\input{common_conv_20261127.source}" in main
abstract_template = (CODE / "paper_abstract_no_conv.source.tex").read_text()
abstract_prefix = abstract_template.split(" A trained Kimi-K3 dense decoder layer records")[0]
assert abstract_prefix != abstract_template
abstract = abstract_prefix + (
    r" A trained Kimi-K3 dense decoder layer records a \CommonKThreeLayerGM{}$\times$ complete-prefill-layer ratio "
    r"while its KDA core records \CommonKThreeCoreGM{}$\times$. "
    r"Across \CommonServingCompleteCases{}/6 complete A3B cases (\CommonServingMatched{}/\CommonServingCells{} case/load cells passing geometry and reference-output controls), "
    r"the paired e2e-total ratio is \CommonServingEndToEndTotalGM{}$\times$ while the "
    r"prefill core records \CommonServingPrefillKernelGM{}$\times$ and the complete prefill layer records "
    r"\CommonServingPrefillLayerGM{}$\times$. Reference A/B token IDs agree in "
    r"\CommonServingBaselineSameOutputs{}/\CommonServingBaselineTotalOutputs{} requests, and reference A/AMX IDs agree in "
    r"\CommonServingSameOutputs{}/\CommonServingTotalOutputs{} requests; the serving observation also "
    r"depends on the generated path and scheduler."
)
conclusion_start = main.index(r"\section{Conclusion}")
conclusion_end = main.index(r"\FloatBarrier", conclusion_start)
conclusion = (
    r"\section{Conclusion}" + "\n" + r"\label{sec:conclusion}" + "\n"
    r"KDA's GPU dataflow exposes sequence parallelism through state-independent chunk transformations. "
    r"On AMX, request/head ownership, direct state-conditioned solving, and register/cache-aware operand "
    r"lifetimes reduce the work on the critical owner. Our GPU/CPU models connect this choice to program "
    r"capacity, inverse work, operand preparation, and load balance. A \ParamPrefillGM{}$\times$ "
    r"geometric-mean complete-prefill gain over a tuned GPU-flow CPU port and fixed-chunk complete-call "
    r"ablations support the architectural redesign. The trained Kimi-K3 layer has a "
    r"\CommonKThreeLayerGM{}$\times$ complete-prefill-layer ratio despite a "
    r"\CommonKThreeCoreGM{}$\times$ KDA-core ratio. With identical surrounding model operations, complete "
    r"A3B serving has a \CommonServingEndToEndTotalGM{}$\times$ complete-case e2e-total ratio and a "
    r"\CommonServingPrefillLayerGM{}$\times$ observed complete prefill-layer ratio. Core-share estimates "
    r"predict only a small direct layer gain; output-path changes and serving variability limit "
    r"causal attribution at the layer and E2E boundaries." + "\n"
)
main = main[:conclusion_start] + conclusion + main[conclusion_end:]
for old, backup in (("main.tex", "main.pre_common_conv_20261127.tex"),
                    ("main.pdf", "main.pre_common_conv_20261127.pdf")):
    src = PAPER / old
    dst = PAPER / backup
    if src.exists() and not dst.exists():
        shutil.copy2(src, dst)
(PAPER / "main.source.tex").write_text(main)
(PAPER / "main.tex").write_text(main)
(PAPER / "abstract.source.tex").write_text(abstract)
receipt = dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    render_source_sha256=sha(__file__),
    serving_analysis_sha256=sha(SERVE_PATH),
    k3_analysis_sha256=sha(K3_PATH),
    paper_sources={p.name: sha(p) for p in (
        PAPER / "main.tex", PAPER / "abstract.source.tex",
        PAPER / "common_conv_20261127.source.tex",
        PAPER / "common_conv_20261127_appendix.source.tex")},
    generated=[macros_path, k3_path, serve_path, appendix_path],
    serving_complete_cases=primary_cases,
    serving_primary_cells=match,
    serving_validated_cells=valid_cells,
    serving_total_cells=cells,
    serving_baseline_output_matches=dict(identical=baseline_same,total=baseline_total),
    serving_campaign_status_complete=serve["campaign_status_complete"],
    serving_campaign_terminal_error=serve["campaign_terminal_error"],
    serving_shape_warmups=serve["shape_warmups"],
    serving_aa_sensitivity=aa,
)
(SERVE_DIR / "paper_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2), flush=True)
