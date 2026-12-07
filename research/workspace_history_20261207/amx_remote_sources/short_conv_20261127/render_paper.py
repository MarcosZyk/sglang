"""Render A3B short-convolution factorial tables for the working paper inside Docker."""
from collections import Counter
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import math
import statistics

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
parser = argparse.ArgumentParser()
parser.add_argument("--out", default="a3b_factorial_v1")
args = parser.parse_args()
CAMPAIGN = ROOT / "reports/kda_system/short_conv_20261127" / args.out
GEN = ROOT / "paper/generated"
GEN.mkdir(parents=True, exist_ok=True)
data = json.loads((CAMPAIGN / "seven_metrics.json").read_text())
status = json.loads((CAMPAIGN / "status.json").read_text())
k3_path = ROOT / "reports/kda_system/short_conv_20261127/k3_layer_v3/SUMMARY.json"
k3 = json.loads(k3_path.read_text())
assert data["complete"] and status["complete"] and k3["complete"]
assert data["processes"] == 3 and data["cohorts"] == 90
assert len(data["cases"]) == 6
NAMES = (
    "prefill-kernel", "prefill-KDA-layer", "e2e-prefill",
    "decode-kernel", "decode-KDA-layer", "e2e-decode", "e2e-total",
)
assert tuple(data["metric_order"]) == NAMES
VARIANTS = ("core_only", "conv_only", "both")
ARM_NAMES = {"core_only": "Core", "conv_only": "Conv", "both": "Both"}
DISPLAY = (
    "Prefill core", "Prefill layer 1", "E2E prefill",
    "Decode core", "Decode layer 1", "E2E decode", "E2E total",
)
CASES = {
    "S_B1": "S/B1", "M_B1": "M/B1", "L_B1": "L/B1",
    "M_B4_equal": "M/B4 equal", "M_B8_equal": "M/B8 equal",
    "M_B4_ragged": "M/B4 ragged",
}
PAIRS = len(data["pairs"])
assert PAIRS == len(data["cases"]) * data["processes"] == 18
COUNTS = data["matched_counts"]
assert all(0 < COUNTS[v] <= PAIRS for v in VARIANTS)


def gm(vals):
    vals = list(vals)
    assert vals and all(x > 0 for x in vals)
    return math.exp(statistics.mean(math.log(x) for x in vals))


def write_tex(filename, lines):
    path = GEN / filename
    path.write_text("\n".join(lines) + "\n")
    return str(path.relative_to(ROOT))


by = {(r["case"], r["variant"], r["metric"]): r for r in data["case_rows"]}
all_by = {(r["case"], r["variant"], r["metric"]): r for r in data["case_rows_all"]}
assert len(all_by) == len(data["cases"]) * len(VARIANTS) * len(NAMES)
matched_label = ", ".join(
    f"{ARM_NAMES[v].lower()} {COUNTS[v]}/{PAIRS}" for v in VARIANTS
)
main = [
    r"\begin{table}[t]", r"\centering\footnotesize",
    r"\setlength{\tabcolsep}{4pt}",
    (r"\caption{A3B KDA-core $\times$ short-convolution factorial across six frozen serving workloads and three independent model loads. "
     + "Geometry-matched cells: " + matched_label
     + r". Each entry is the geometric mean of within-load paired ratios on that arm's matched cells; an arm with fewer than 18 cells has no complete-matrix estimate. Core is layer-1 recurrence, layer is inclusive decoder layer 1, and E2E is the median request.}"),
    r"\label{tab:short-conv-seven}", r"\begin{tabular}{@{}lrrr@{}}",
    r"\toprule", "Metric & Core only & Conv only & Both " + r"\\", r"\midrule",
]
for name, title in zip(NAMES, DISPLAY):
    values = [data["overall_paired_gm"][v][name] for v in VARIANTS]
    main.append(
        f"{title} & {values[0]:.3f}$\\times$ & {values[1]:.3f}$\\times$ & "
        f"{values[2]:.3f}$\\times$ " + r"\\"
    )
main += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
main += [
    r"\begin{table}[t]", r"\centering\footnotesize",
    r"\setlength{\tabcolsep}{4pt}",
    (r"\caption{As-served A3B E2E gain over all 18 paired cells, including any scheduling changes in actual forward geometry. "
     r"These ratios retain the same frozen requests and output-token counts; they are system outcomes, not matched-geometry operator attribution.}"),
    r"\label{tab:short-conv-as-served}", r"\begin{tabular}{@{}lrrr@{}}",
    r"\toprule", "Metric & Core only & Conv only & Both " + r"\\", r"\midrule",
]
for name, title in (
    ("e2e-prefill", "E2E prefill"),
    ("e2e-decode", "E2E decode"),
    ("e2e-total", "E2E total"),
):
    values = [data["all_observed_paired_gm"][v][name] for v in VARIANTS]
    main.append(
        f"{title} & {values[0]:.3f}$\\times$ & {values[1]:.3f}$\\times$ & "
        f"{values[2]:.3f}$\\times$ " + r"\\"
    )
main += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
main_path = write_tex("short_conv_20261127_main.tex", main)

appendix = [
    r"\FloatBarrier",
    r"\section{Short-convolution factorial: seven-metric case tables}",
    r"\label{sec:short-conv-appendix}",
    (r"Milliseconds below are medians across the listed matched model loads; gains and ranges use paired within-load ratios. "
     r"The reference median is specific to each arm's matched cells, so displayed medians need not divide to the gain. "
     r"A/A differences are the median absolute reference A/B difference in milliseconds. "
     r"The machine-readable report retains all process ratios, output hashes, and forward geometry."),
]
for case in data["cases"]:
    appendix += [
        r"\begin{table}[ht]", r"\centering\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{A3B {CASES[case]}: seven-metric paired comparison.}}",
        rf"\label{{tab:short-conv-{case.lower().replace('_', '-')}}}",
        r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule",
        "Metric & Arm & $n$ & Ref ms & Arm ms & GM & Min & Max & A/A $\\Delta$ ms " + r"\\",
        r"\midrule",
    ]
    for name, title in zip(NAMES, DISPLAY):
        for variant in VARIANTS:
            row = by.get((case, variant, name))
            if row is None:
                appendix.append(f"{title} & {ARM_NAMES[variant]} & 0 & -- & -- & -- & -- & -- & -- " + r"\\")
                continue
            appendix.append(
                f"{title} & {ARM_NAMES[variant]} & {row['processes']} & "
                f"{row['baseline_median_ms']:.1f} & {row['candidate_median_ms']:.1f} & "
                f"{row['paired_gm']:.3f} & {row['gain_min']:.3f} & "
                f"{row['gain_max']:.3f} & {row['AA_diff_median_ms']:.1f} " + r"\\"
            )
    appendix += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

appendix += [
    r"\begin{table}[ht]", r"\centering\scriptsize",
    r"\setlength{\tabcolsep}{5pt}",
    (r"\caption{As-served E2E total ratios across all three model loads for every A3B case. "
     r"Matched gives the number of loads whose actual forward geometry equals the reference for that arm. "
     r"All ratios use the same offered requests and token counts, while actual scheduling may change.}"),
    r"\label{tab:short-conv-as-served-cases}",
    r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
    "Case & Arm & Matched & Ref ms & Arm ms & Paired GM " + r"\\", r"\midrule",
]
for case in data["cases"]:
    for variant in VARIANTS:
        row = all_by[(case, variant, "e2e-total")]
        matched = by.get((case, variant, "e2e-total"))
        n_matched = 0 if matched is None else matched["processes"]
        appendix.append(
            f"{CASES[case]} & {ARM_NAMES[variant]} & {n_matched}/3 & "
            f"{row['baseline_median_ms']:.1f} & {row['candidate_median_ms']:.1f} & "
            f"{row['paired_gm']:.3f} " + r"\\"
        )
appendix += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

mismatches = data["geometry_mismatches"]
baseline_mismatches = data.get("baseline_geometry_mismatches", [])
if mismatches:
    appendix += [
        r"\paragraph{Forward-geometry deviations.}",
        (r"The following cells are excluded from the matched-geometry table and remain in the as-served E2E table. "
         r"Forward counts include all actual prefill and decode calls in the cohort."),
        r"\begin{itemize}",
    ]
    for item in mismatches:
        base = Counter(int(record[0]) for record in item["baseline"])
        base_b = Counter(int(record[0]) for record in item.get("baseline_B", item["baseline"]))
        candidate = Counter(int(record[0]) for record in item["candidate"])
        if base == base_b:
            detail = (f"reference prefill/decode {base[1]}/{base[2]}, "
                      f"candidate {candidate[1]}/{candidate[2]} forwards.")
        else:
            detail = (f"reference A prefill/decode {base[1]}/{base[2]}, "
                      f"reference B {base_b[1]}/{base_b[2]}, "
                      f"candidate {candidate[1]}/{candidate[2]} forwards.")
        appendix.append(
            rf"\item {CASES[item['case']]}, load {item['rep']}, {ARM_NAMES[item['variant']]}: " + detail
        )
    appendix += [r"\end{itemize}"]

diag = {(x["rep"], x["label"]): x for x in data["diagnostic"]}
assert len(diag) == 6
profile_prefill = gm(
    diag[(rep, "reference_A")]["prefill_layer1_conv_ms"] /
    diag[(rep, "conv_only")]["prefill_layer1_conv_ms"]
    for rep in range(3)
)
profile_decode = gm(
    diag[(rep, "reference_A")]["decode_layer1_conv_ms"] /
    diag[(rep, "conv_only")]["decode_layer1_conv_ms"]
    for rep in range(3)
)
cost_model = sorted(data["cost_model"], key=lambda x: x["rep"])
assert len(cost_model) == 3
appendix += [
    r"\begin{table}[ht]", r"\centering\scriptsize",
    r"\setlength{\tabcolsep}{5pt}",
    (r"\caption{B4 prefill convolution cost-model check. The first three columns come from separately instrumented stage profiles. "
     r"The last column is the uninstrumented complete-layer paired ratio for the same model load. "
     r"Geometry states whether its actual forward sequence matches the reference. "
     r"The prediction substitutes only measured convolution time into the baseline layer.}"),
    r"\label{tab:short-conv-cost-model}",
    r"\begin{tabular}{@{}rrrrrr@{}}", r"\toprule",
    "Load & Conv share & Predicted & Profiled layer & Main layer & Geometry " + r"\\", r"\midrule",
]
for row in cost_model:
    appendix.append(
        f"{row['rep']} & {row['baseline_conv_fraction']*100:.1f}\\% & "
        f"{row['amdahl_layer_gain']:.3f} & {row['profiled_layer_gain']:.3f} & "
        f"{row['unprofiled_paired_layer_gain']:.3f} & "
        f"{'yes' if row['geometry_match'] else 'no'} " + r"\\"
    )
appendix += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
appendix += [
    r"\begin{table}[ht]", r"\centering\scriptsize",
    r"\setlength{\tabcolsep}{4pt}",
    (r"\caption{Trained Kimi-K3 dense decoder layer~0 with the final recurrence core held fixed. "
     r"The convolution column aggregates its three separate Q/K/V calls. "
     r"Each gain is a geometric mean of three paired process ratios; parenthesized values are process ranges. "
     r"The B4 one-token replay invokes the layer harness's prefill-style convolution.}"),
    r"\label{tab:short-conv-k3-layer}",
    r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
    "Case & B/T & Conv ref/direct ms & Conv GM (range) & Layer ref/direct ms & Layer GM (range) & Conv share & Amdahl " + r"\\",
    r"\midrule",
]
K3_CASES = (
    ("chat_square", "Chat", "1/256"),
    ("large_observation", "Long", "1/1024"),
    ("ragged_batch", "Ragged", "2/64+384"),
    ("replayed_decode_b4", "Replay", "4/1"),
)
for key, title, shape in K3_CASES:
    row = k3["cases"][key]
    conv = row["metrics"]["conv_ms"]
    layer = row["metrics"]["layer_ms"]
    appendix.append(
        f"{title} & {shape} & "
        f"{conv['baseline_median_ms']:.2f}/{conv['candidate_median_ms']:.2f} & "
        f"{conv['paired_gm']:.3f} ({conv['gain_min']:.3f}--{conv['gain_max']:.3f}) & "
        f"{layer['baseline_median_ms']:.2f}/{layer['candidate_median_ms']:.2f} & "
        f"{layer['paired_gm']:.3f} ({layer['gain_min']:.3f}--{layer['gain_max']:.3f}) & "
        f"{row['cost_model']['conv_fraction']*100:.1f}\\% & "
        f"{row['cost_model']['amdahl_layer_gain']:.3f} " + r"\\"
    )
appendix += [r"\bottomrule", r"\end{tabular}", r"\end{table}", r"\FloatBarrier"]
appendix_path = write_tex("short_conv_20261127_appendix.tex", appendix)


def macro(name, value):
    return rf"\newcommand{{\{name}}}{{{value}}}"


overall = data["overall_paired_gm"]
as_served = data["all_observed_paired_gm"]
matches = data["output_matches"]
assert matches["conv_only"][1] == matches["both"][1]
macros = [
    macro("ShortConvOnlyPrefillLayerGM", f'{overall["conv_only"]["prefill-KDA-layer"]:.3f}'),
    macro("ShortConvOnlyDecodeLayerGM", f'{overall["conv_only"]["decode-KDA-layer"]:.3f}'),
    macro("ShortConvOnlyEndToEndGM", f'{overall["conv_only"]["e2e-total"]:.3f}'),
    macro("ShortConvBothEndToEndGM", f'{overall["both"]["e2e-total"]:.3f}'),
    macro("ShortConvBothPrefillLayerGM", f'{overall["both"]["prefill-KDA-layer"]:.3f}'),
    macro("ShortConvBothDecodeLayerGM", f'{overall["both"]["decode-KDA-layer"]:.3f}'),
    macro("ShortConvAsServedOnlyEndToEndGM", f'{as_served["conv_only"]["e2e-total"]:.3f}'),
    macro("ShortConvAsServedBothEndToEndGM", f'{as_served["both"]["e2e-total"]:.3f}'),
    macro("ShortConvProfilePrefill", f"{profile_prefill:.3f}"),
    macro("ShortConvProfileDecode", f"{profile_decode:.3f}"),
    macro("ShortConvBaselineFractionPct", f"{statistics.median(x['baseline_conv_fraction'] for x in cost_model)*100:.1f}"),
    macro("ShortConvAmdahlPredictGM", f"{gm(x['amdahl_layer_gain'] for x in cost_model):.3f}"),
    macro("ShortConvMatchedCore", str(COUNTS["core_only"])),
    macro("ShortConvMatchedConv", str(COUNTS["conv_only"])),
    macro("ShortConvMatchedBoth", str(COUNTS["both"])),
    macro("ShortConvCellTotal", str(PAIRS)),
    macro("ShortConvGeometryMismatchCells", str(len(mismatches))),
    macro("ShortConvBaselineMatched", str(PAIRS - len(baseline_mismatches))),
    macro("ShortConvIdenticalOutputs", str(matches["conv_only"][0])),
    macro("ShortConvTotalOutputs", str(matches["conv_only"][1])),
    macro("ShortConvBothIdenticalOutputs", str(matches["both"][0])),
    macro("ShortConvKThreePrefillLayerGM", f'{k3["prefill_layer_gm"]:.3f}'),
    macro("ShortConvKThreeDecodeLayerGM", f'{k3["decode_layer_gm"]:.3f}'),
]
macro_path = write_tex("short_conv_20261127_macros.tex", macros)
receipt = {
    "complete": True,
    "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "campaign": str(CAMPAIGN.relative_to(ROOT)),
    "campaign_seven_metrics_sha256": hashlib.sha256((CAMPAIGN / "seven_metrics.json").read_bytes()).hexdigest(),
    "render_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "k3_summary_sha256": hashlib.sha256(k3_path.read_bytes()).hexdigest(),
    "main_table": main_path,
    "appendix_tables": appendix_path,
    "macros": macro_path,
    "matched_counts": COUNTS,
    "geometry_mismatch_cells": len(mismatches),
    "baseline_geometry_mismatch_cells": len(baseline_mismatches),
    "profile_prefill_conv_gm": profile_prefill,
    "profile_decode_conv_gm": profile_decode,
}
(CAMPAIGN / "paper_table_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
