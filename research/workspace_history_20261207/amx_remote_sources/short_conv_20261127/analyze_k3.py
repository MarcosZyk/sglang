"""Summarize three trained K3 layer0 convolution ablation processes."""
from pathlib import Path
import argparse,datetime,json,math,statistics
assert Path("/.dockerenv").exists()
parser=argparse.ArgumentParser();parser.add_argument("--out",default="k3_layer");args=parser.parse_args()
ROOT=Path("/workspace");D=ROOT/"reports/kda_system/short_conv_20261127"/args.out
runs=[json.loads((D/f"worker_r{rep}.json").read_text()) for rep in range(3)]
assert all(r["complete"] and r["width"]==4 and r["channels_per_qkv"]==12288 for r in runs)
assert len({r["conv_binary_sha256"] for r in runs})==1
cases=["chat_square","large_observation","ragged_batch","replayed_decode_b4"]
def gm(values):
 values=list(values);assert values and all(x>0 for x in values)
 return math.exp(statistics.mean(math.log(x) for x in values))
by={}
for case in cases:
 rows=[next(x for x in run["rows"] if x["case"]==case) for run in runs]
 assert all(row["checks"]["reference"]["output"]["normalized_rms"]<.02 and
            row["checks"]["direct"]["output"]["normalized_rms"]<.02 for row in rows)
 stats={}
 for metric in ("conv_ms","core_ms","layer_ms","prepare_ms","finish_ms"):
  gains=[row["ratios"][metric] for row in rows]
  base=[statistics.mean(row["medians"][arm][metric] for arm in ("reference_A","reference_B")) for row in rows]
  cand=[statistics.mean(row["medians"][arm][metric] for arm in ("direct_A","direct_B")) for row in rows]
  stats[metric]=dict(baseline_median_ms=statistics.median(base),
                     candidate_median_ms=statistics.median(cand),
                     paired_gm=gm(gains),gain_min=min(gains),gain_max=max(gains))
 base_layer=stats["layer_ms"]["baseline_median_ms"]
 base_conv=stats["conv_ms"]["baseline_median_ms"]
 direct_conv=stats["conv_ms"]["candidate_median_ms"]
 cost_model=dict(conv_fraction=base_conv/base_layer,
                 amdahl_layer_gain=base_layer/(base_layer-base_conv+direct_conv))
 by[case]=dict(lengths=rows[0]["lengths"],batch=rows[0]["batch"],metrics=stats,cost_model=cost_model,
               baseline_AA=[row["aa_deviation"]["reference"] for row in rows],
               candidate_AA=[row["aa_deviation"]["direct"] for row in rows],
               validation=[row["checks"] for row in rows])
summary=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             model="moonshotai/Kimi-K3",revision=runs[0]["revision"],layer=0,
             width=4,channels_per_qkv=12288,separate_qkv_calls=3,
             processes=3,cases=by,
             prefill_core_gm=gm(by[c]["metrics"]["core_ms"]["paired_gm"] for c in cases[:3]),
             prefill_layer_gm=gm(by[c]["metrics"]["layer_ms"]["paired_gm"] for c in cases[:3]),
             prefill_conv_gm=gm(by[c]["metrics"]["conv_ms"]["paired_gm"] for c in cases[:3]),
             decode_core_gm=by[cases[3]]["metrics"]["core_ms"]["paired_gm"],
             decode_layer_gm=by[cases[3]]["metrics"]["layer_ms"]["paired_gm"],
             decode_conv_gm=by[cases[3]]["metrics"]["conv_ms"]["paired_gm"],
             conv_binary_sha256=runs[0]["conv_binary_sha256"])
(D/"SUMMARY.json").write_text(json.dumps(summary,indent=2)+"\n")
lines=["# Kimi-K3 trained decoder layer0 short-convolution ablation","",
       "Both arms use the same final AMX recurrence core. Only the three trained W=4 Q/K/V short convolutions change. Three independent Docker processes; A/B controls within each process. The one-token replayed decode invokes the harness's prefill-style convolution call; it does not exercise the SGLang decode convolution operator. No full K3 serving run.","",
       "|Case|Conv baseline ms|Conv direct ms|Conv paired GM|Conv paired range|Conv share|Amdahl layer estimate|Layer paired GM|Core paired GM|Baseline A/A range|",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for case in cases:
 x=by[case];conv=x["metrics"]["conv_ms"];layer=x["metrics"]["layer_ms"];core=x["metrics"]["core_ms"]
 aa=x["baseline_AA"]
 lines.append(f'|{case}|{conv["baseline_median_ms"]:.2f}|{conv["candidate_median_ms"]:.2f}|{conv["paired_gm"]:.3f}×|{conv["gain_min"]:.3f}–{conv["gain_max"]:.3f}×|{x["cost_model"]["conv_fraction"]*100:.1f}%|{x["cost_model"]["amdahl_layer_gain"]:.3f}×|{layer["paired_gm"]:.3f}×|{core["paired_gm"]:.3f}×|{min(aa)*100:.1f}%–{max(aa)*100:.1f}%|')
lines+=["","The Amdahl estimate substitutes only the convolution median into the baseline layer median; paired layer gains can differ because the remaining work and cache behavior also vary. The unchanged recurrence core ratios are null controls, not KDA core speedups.","","## Seven-metric boundary","",
       "|Metric|K3 result|","|---|---:|",
       f'|prefill-kernel|{summary["prefill_core_gm"]:.3f}×|',
       f'|prefill-KDA-layer|{summary["prefill_layer_gm"]:.3f}×|',
       "|e2e-prefill|N/A: no K3 full serving|",
       f'|decode-kernel|{summary["decode_core_gm"]:.3f}×|',
       f'|decode-KDA-layer|{summary["decode_layer_gm"]:.3f}×|',
       "|e2e-decode|N/A: no K3 full serving|",
       "|e2e-total|N/A: no K3 full serving|",
       "","All trained-layer outputs and recurrent states pass the existing normalized-RMS oracle threshold of 0.02. High A/A ratios remain visible in the table; no E2E claim is made."]
(D/"SUMMARY.md").write_text("\n".join(lines)+"\n")
print(json.dumps(dict(prefill_conv_gm=summary["prefill_conv_gm"],
 prefill_layer_gm=summary["prefill_layer_gm"],
 decode_conv_gm=summary["decode_conv_gm"],
 decode_layer_gm=summary["decode_layer_gm"]),indent=2))
