"""Render the A3B KDA layer length-sweep share chart."""
import argparse
import json
from pathlib import Path

assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("--summary", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

body = json.loads(Path(args.summary).read_text())
lengths = body["lengths"]
keys = ["input_projection", "kda_operator", "output_projection",
        "moe_routed", "moe_other", "layer_other"]
labels = ["Input projection", "KDA operator", "Output projection",
          "Routed MoE", "Other MoE", "Norms and other"]
colors = ["#4063a8", "#2a9d8f", "#89b0ae", "#e76f51", "#f4a261", "#b8bec8"]
fig, axes = plt.subplots(2, 1, figsize=(11.2, 8.4), layout="constrained",
                         gridspec_kw={"height_ratios": [2.4, 1]})
left = [0.0] * len(lengths)
for key, label, color in zip(keys, labels, colors):
    vals = [body["summary"][str(length)]["group_share_mean_pct"][key]
            for length in lengths]
    axes[0].barh([str(x) for x in lengths], vals, left=left, label=label,
                 color=color, edgecolor="white", linewidth=0.45, height=0.74)
    left = [a+b for a,b in zip(left, vals)]
axes[0].set_xlim(0, 100)
axes[0].invert_yaxis()
axes[0].set_xlabel("Share of complete KDA decoder-layer latency (%)")
axes[0].set_ylabel("Input tokens")
axes[0].grid(axis="x", alpha=0.18)
axes[0].set_axisbelow(True)
axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               fontsize=9, frameon=False)
axes[0].set_title("A3B layer 1 prefill: phase shares vs. sequence length", pad=44)
for key, label, color in (
    ("layer_total", "Complete layer", "#202835"),
    ("kda_operator", "KDA operator", "#2a9d8f"),
    ("moe_routed", "Routed MoE", "#e76f51"),
    ("recurrence", "Recurrence core", "#145d53"),
):
    vals = [body["summary"][str(length)]["stage_median_ms"][key]
            for length in lengths]
    axes[1].plot(lengths, vals, marker="o", linewidth=2, markersize=4.5,
                 label=label, color=color)
axes[1].set_xscale("log", base=2)
axes[1].set_xticks(lengths, [str(x) for x in lengths])
axes[1].set_xlabel("Input tokens")
axes[1].set_ylabel("Median latency (ms)")
axes[1].grid(alpha=0.18)
axes[1].legend(ncol=4, fontsize=9, frameon=False)
fig.savefig(args.output, dpi=170, facecolor="white")
print(args.output)
