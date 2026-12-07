"""Render the final 2026-11-26 KDA result tables from audited Docker reports."""
from pathlib import Path
import hashlib
import json
import math
import statistics

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
REPORT = ROOT / "reports/kda_system/serving_layer_ablation_20261126"
SERVING = REPORT / "a3b_e2e_v2"
GENERATED = ROOT / "paper/generated"

def load(path):
    return json.loads(path.read_text())

def gm(values):
    values = list(values)
    assert values and all(x > 0 and math.isfinite(x) for x in values)
    return math.exp(statistics.mean(math.log(x) for x in values))

def tex_case(name):
    return {
        "M_B1": "M/B1",
        "L_B1": "L/B1",
        "M_B4_ragged": "M/B4 ragged",
        "chat_square": "Chat",
        "large_observation": "Long observation",
        "ragged_batch": "Ragged batch",
        "replayed_decode_b4": "Decode B4",
        "S_B1": "S/B1",
        "M_B4_equal": "M/B4 equal",
        "M_B8_equal": "M/B8 equal",
    }[name]

def number(x, digits=3):
    assert math.isfinite(x)
    return f"{x:.{digits}f}"

kernel = load(REPORT / "kernel_layer_summary.json")
serving = load(SERVING / "analysis.json")
audit = load(SERVING / "AUDIT.json")
assert kernel["complete"] and serving["complete"] and audit["complete"]
assert serving["completed_cohorts"] == 54 and serving["complete_pairs"] == 18
assert len(kernel["ablation"]) == 3 and len(kernel["k3_layer"]) == 4
assert all(v["complete"] for v in kernel["ablation"].values())
assert all(v["complete"] for v in kernel["k3_layer"].values())
assert len(serving["results"]) == 6

def arm_values(entry):
    return entry["metrics"]["complete_kda_ms"]["processes"]

def arm(p, name):
    if name == "port":
        return statistics.median(p["arms_ms"][a] for a in ("port_A", "port_B"))
    if name == "final":
        return statistics.median(p["arms_ms"][a] for a in ("final_A", "final_B"))
    return p["arms_ms"][name]

def arm_ratio(entry, numerator, denominator):
    return gm(arm(p, numerator) / arm(p, denominator) for p in arm_values(entry))

def arm_median(entry, name):
    return statistics.median(arm(p, name) for p in arm_values(entry))

ablation_lines = [
    r"\begin{table*}[t]",
    r"\centering\small",
    r"\setlength{\tabcolsep}{3.2pt}",
    r"\caption{Complete-call A3B KDA ablation at 64 cores on trained first-KDA-layer operands. The first three numeric columns are cross-process medians in milliseconds. Ratios are paired geometric means over three accepted processes; values above one favor the owner, smaller chunk, or enabled component named in that column. The C64 port-to-owner comparison changes the dataflow jointly; the following columns isolate chunk size and local deletions.}",
    r"\label{tab:final-complete-ablation}",
    r"\begin{tabular}{@{}lrrrcccccc@{}}",
    r"\toprule",
    r"Case & Port C64 & Owner C64 & Final C32 & Flow & Chunk & All local & Row & Coeff. & BF16 \\",
    r"\midrule",
]
for name in ("M_B1", "L_B1", "M_B4_ragged"):
    e = kernel["ablation"][name]
    vals = [
        tex_case(name),
        number(arm_median(e, "port")),
        number(arm_median(e, "owner_C64")),
        number(arm_median(e, "final")),
        number(arm_ratio(e, "port", "owner_C64")),
        number(arm_ratio(e, "owner_C64", "final")),
        number(arm_ratio(e, "base_owner", "final")),
        number(arm_ratio(e, "row_off", "final")),
        number(arm_ratio(e, "coefficient_off", "final")),
        number(arm_ratio(e, "direct_bf16_off", "final")),
    ]
    ablation_lines.append(" & ".join(vals) + r" \\")
ablation_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

k3_lines = [
    r"\begin{table*}[t]",
    r"\centering\small",
    r"\setlength{\tabcolsep}{5pt}",
    r"\caption{One complete trained Kimi-K3 dense decoder layer 0. Milliseconds are cross-process medians; ratios are paired geometric means over three accepted fresh processes. KDA core time is included in the layer time. Decode B4 is a retained one-token-per-sequence replay, not full-model K3 serving.}",
    r"\label{tab:final-k3-layer}",
    r"\begin{tabular}{@{}lrrrrrr@{}}",
    r"\toprule",
    r"Case & Port layer & AMX layer & Layer ratio & Port KDA & AMX KDA & KDA ratio \\",
    r"\midrule",
]
for name in ("chat_square", "large_observation", "ragged_batch", "replayed_decode_b4"):
    e = kernel["k3_layer"][name]
    layer = e["metrics"]["layer_ms"]
    core = e["metrics"]["core_ms"]
    k3_lines.append(" & ".join([
        tex_case(name),
        number(layer["baseline_median_ms"]),
        number(layer["optimized_median_ms"]),
        number(layer["paired_gm"]),
        number(core["baseline_median_ms"]),
        number(core["optimized_median_ms"]),
        number(core["paired_gm"]),
    ]) + r" \\")
k3_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

serve_lines = [
    r"\begin{table*}[t]",
    r"\centering\footnotesize",
    r"\setlength{\tabcolsep}{3.5pt}",
    r"\caption{Complete Kimi Linear 48B-A3B CPU serving on six retained ServeGen-derived geometries, with three independent model loads and 128 generated tokens per request. E2E columns are median request milliseconds across loads. All ratios are paired tuned-port/AMX geometric means, so they need not equal the quotient of the two displayed medians. The prefill layer-1 clock is measured inside actual model forwards.}",
    r"\label{tab:final-a3b-serving}",
    r"\begin{tabular}{@{}lrrr r c c c c c@{}}",
    r"\toprule",
    r"Case & $B$ & Input tokens & Port E2E & AMX E2E & E2E & TTFT & TPOT & Prefill KDA & Prefill layer 1 \\",
    r"\midrule",
]
for e in serving["results"]:
    m = e["metrics"]
    serve_lines.append(" & ".join([
        tex_case(e["case"]),
        str(e["B"]),
        str(e["total_input_tokens"]),
        number(m["e2e_ms"]["baseline_ms"]),
        number(m["e2e_ms"]["optimized_ms"]),
        number(m["e2e_ms"]["paired_GM"], 4),
        number(m["ttft_ms"]["paired_GM"], 4),
        number(m["tpot_ms"]["paired_GM"], 4),
        number(m["prefill_core_ms"]["paired_GM"], 3),
        number(m["prefill_layer1_ms"]["paired_GM"], 3),
    ]) + r" \\")
serve_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]

appendix_lines = [
    r"\begin{table}[h]",
    r"\centering\scriptsize",
    r"\setlength{\tabcolsep}{3pt}",
    r"\caption{Additional complete-model A3B clocks. Each port/AMX pair gives cross-load medians in milliseconds; ratios are paired geometric means. Layer-1 clocks are inclusive and summed over actual forwards.}",
    r"\label{tab:final-a3b-clocks}",
    r"\begin{tabular}{@{}lrrrrrr@{}}",
    r"\toprule",
    r"Case & Prefill layer 1 P/A & Decode layer 1 P/A & Total KDA P/A & Decode KDA ratio & Cohort ratio & E2E range \\",
    r"\midrule",
]
for e in serving["results"]:
    m = e["metrics"]
    def pair(key):
        z = m[key]
        return number(z["baseline_ms"], 2) + "/" + number(z["optimized_ms"], 2)
    z = m["e2e_ms"]
    appendix_lines.append(" & ".join([
        tex_case(e["case"]),
        pair("prefill_layer1_ms"),
        pair("decode_layer1_ms"),
        pair("total_core_ms"),
        number(m["decode_core_ms"]["paired_GM"], 3),
        number(m["cohort_elapsed_ms"]["paired_GM"], 4),
        number(min(z["ratios"]), 3) + "--" + number(max(z["ratios"]), 3),
    ]) + r" \\")
appendix_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

def command(name, value):
    return rf"\newcommand{{\{name}}}{{{value}}}"

all_k3_layer_ratios = [
    p["ratio"]
    for e in kernel["k3_layer"].values()
    for p in e["metrics"]["layer_ms"]["processes"]
]
all_k3_core_ratios = [
    p["ratio"]
    for e in kernel["k3_layer"].values()
    for p in e["metrics"]["core_ms"]["processes"]
]
all_ablation_ratios = [
    p["ratio"]
    for e in kernel["ablation"].values()
    for p in e["metrics"]["complete_kda_ms"]["processes"]
]
equal_pairs = sum(x["all_three_outputs_equal"] for x in serving["output_checks"])
fractions = [
    e["metrics"]["total_core_ms"]["baseline_ms"] /
    e["metrics"]["cohort_elapsed_ms"]["baseline_ms"]
    for e in serving["results"]
]
macros = {
    "NewAblationGM": number(gm(all_ablation_ratios)),
    "NewKThreeLayerGM": number(gm(all_k3_layer_ratios), 4),
    "NewKThreeCoreGM": number(gm(all_k3_core_ratios), 3),
    "NewServingEndToEndGM": number(serving["full_GMs"]["e2e_ms"], 4),
    "NewServingTTFTGM": number(serving["full_GMs"]["ttft_ms"], 4),
    "NewServingTPOTGM": number(serving["full_GMs"]["tpot_ms"], 4),
    "NewServingPrefillCoreGM": number(serving["full_GMs"]["prefill_core_ms"], 3),
    "NewServingDecodeCoreGM": number(serving["full_GMs"]["decode_core_ms"], 3),
    "NewServingPrefillLayerGM": number(serving["full_GMs"]["prefill_layer1_ms"], 3),
    "NewServingDecodeLayerGM": number(serving["full_GMs"]["decode_layer1_ms"], 3),
    "NewServingEqualPairs": str(equal_pairs),
    "NewServingCoreFractionMin": number(100 * min(fractions), 2),
    "NewServingCoreFractionMax": number(100 * max(fractions), 2),
}
GENERATED.mkdir(parents=True, exist_ok=True)
(GENERATED / "serving_layer_ablation_20261126_macros.tex").write_text(
    "\n".join(command(k, v) for k, v in macros.items()) + "\n"
)
(GENERATED / "serving_layer_ablation_20261126_tables.tex").write_text(
    "\n".join(ablation_lines + k3_lines + serve_lines) + "\n"
)
for suffix, lines in (("ablation", ablation_lines), ("k3", k3_lines), ("serving", serve_lines)):
    (GENERATED / f"serving_layer_ablation_20261126_{suffix}.tex").write_text(
        "\n".join(lines) + "\n"
    )
(GENERATED / "serving_layer_ablation_20261126_appendix_tables.tex").write_text(
    "\n".join(appendix_lines) + "\n"
)
summary = {
    "macros": macros,
    "source_sha256": {
        "kernel_layer_summary": hashlib.sha256((REPORT / "kernel_layer_summary.json").read_bytes()).hexdigest(),
        "serving_analysis": hashlib.sha256((SERVING / "analysis.json").read_bytes()).hexdigest(),
        "serving_audit": hashlib.sha256((SERVING / "AUDIT.json").read_bytes()).hexdigest(),
    },
}
(REPORT / "paper_result_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2), flush=True)
