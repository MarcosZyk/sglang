"""Export standalone LaTeX tables from the completed, paired prefill matrix."""
from pathlib import Path
import json
assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
DEST = ROOT / "reports/kda_system/prefill_paper_20261203"
d = json.loads((DEST / "summary.json").read_text())
assert d["complete"]
metrics = [("prefill_kernel_ms", "KDA kernel"),
           ("prefill_layer_ms", "Decoder layer 1"),
           ("model_prefill_ms", "Model prefill")]
def pick(length, base, candidate, metric):
    return next(r for r in d["rows"] if
                (r["length"], r["baseline"], r["candidate"], r["metric"]) ==
                (length, base, candidate, metric))
def ratio(r):
    return f"{r['speedup']:.3f}" + (r"$^{\dagger}$" if not r["aa_pass"] else "")
main = [
    "% Generated only from the completed three-load experiment.",
    "% Requires booktabs. Daggers retain results failing max A/A <= 5%.",
    r"\begin{table*}[t]",
    r"\centering\small",
    r"\caption{Prefill on Kimi-Linear-48B-A3B at a fixed budget of 64 physical CPU cores, batch 1. G is the GPU-dataflow CPU port; S3 uses head serialization, W8 buffering and two value workers. Timings are milliseconds. Speedups use paired A/C/A ratios over three independent model loads; displayed latency medians need not divide to the speedup. $\dagger$: maximum A/A exceeds 5\%.}",
    r"\label{tab:prefill-length}",
    r"\begin{tabular}{r rrr rrr rrr}",
    r"\toprule",
    r" & \multicolumn{3}{c}{KDA recurrence kernel} & \multicolumn{3}{c}{Decoder layer 1} & \multicolumn{3}{c}{Model prefill} \\",
    r"Tokens & G & S3 & Speedup & G & S3 & Speedup & G & S3 & Speedup \\",
    r"\midrule",
]
for length in d["config"]["lengths"]:
    cells = [str(length)]
    for metric, _ in metrics:
        r = pick(length, "G", "S3", metric)
        cells.extend([f"{r['baseline_ms']:.3f}", f"{r['candidate_ms']:.3f}", ratio(r)])
    main.append(" & ".join(cells) + r" \\")
main.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
(DEST / "prefill_main_table.tex").write_text("\n".join(main))
ablation = ["% Requires booktabs. Each contrast has its own paired baseline."]
for metric, label in metrics:
    ablation.extend([
        r"\begin{table}[t]", r"\centering\small",
        "\\caption{Matched-load prefill ablation: " + label +
        r". All variants share the same 64-core budget and input IDs. Step 1 includes C64 to C32; fixed-C64 controls are retained in ablation.csv. Step 2 changes W1 to W8 at C32. Step 3 splits value rows into two workers with private preparation. $\dagger$: maximum A/A exceeds 5\%.}",
        r"\begin{tabular}{r rrrr}", r"\toprule",
        r"Tokens & G$\to$S1 & S1$\to$S2 & S2$\to$S3 & G$\to$S3 \\",
        r"\midrule",
    ])
    for length in d["config"]["lengths"]:
        cells = [str(length)] + [ratio(pick(length, b, c, metric))
                 for b, c in (("G", "S1"), ("S1", "S2"), ("S2", "S3"), ("G", "S3"))]
        ablation.append(" & ".join(cells) + r" \\")
    ablation.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
(DEST / "prefill_ablation_table.tex").write_text("\n".join(ablation))
print("PAPER_LATEX_TABLES_COMPLETE", flush=True)
