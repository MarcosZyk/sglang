"""Recreate paper tables/figure from verified per-core exports. Run in Docker."""
from pathlib import Path
import argparse,csv,json,statistics,hashlib
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent);args=p.parse_args()
root=args.root
verification=json.loads((root/"verification.json").read_text())
assert verification["complete"] and verification["publication_accepted"]
rows=[];pairs=[]
for P in (32,48,64,80):
 d=root/f"p{P}";data=json.loads((d/"kernel_cpp.json").read_text())
 assert data["complete"] and data["cache_policy"]=="cold_all"
 provenance=json.loads((d/"provenance.json").read_text())
 assert provenance["config"]["fixed_projection"] and provenance["restoration_complete"]
 assert provenance["config"]["worker_order"]=="interleaved"
 for row in data["rows"]:
  assert row["cores"]==P and row["pairs"]==3
  row.update(native_tasks=32*row["batch"],native_critical_heads=(32*row["batch"]+P-1)//P,
   base_recurrence_tasks=128*row["batch"],base_critical_tiles=(128*row["batch"]+P-1)//P)
  rows.append(row)
 with (d/"kernel_pairs.csv").open() as f:
  pairs.extend({**r,"cores":P} for r in csv.DictReader(f) if r["metric"]=="decode_cpp_kernel_ms")
assert {(r["cores"],r["batch"]) for r in rows}=={(64,b) for b in (1,2,4,8,16)}|{(n,8) for n in (32,48,64,80)}
assert len(rows)==8 and len(pairs)==24
for name,values in (("kernel_matrix.csv",rows),("kernel_pairs.csv",pairs),
 ("batch64_cpp.csv",sorted([r for r in rows if r["cores"]==64],key=lambda r:r["batch"])),
 ("core_b8_cpp.csv",sorted([r for r in rows if r["batch"]==8],key=lambda r:r["cores"]))):
 with (root/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
(root/"kernel_matrix.json").write_text(json.dumps({"complete":True,"cache_policy":"cold_all","rows":rows,
 "formula":"median over 3 paired (A1+A2)/(2*C); latencies are median arm means",
 "all_samples_preserved":True,"aa_is_descriptive":True,"automatic_reruns":False},indent=2)+"\n")
for name,subset,label in (("batch64_table.tex",sorted([r for r in rows if r["cores"]==64],key=lambda r:r["batch"]),"batch"),
 ("core_b8_table.tex",sorted([r for r in rows if r["batch"]==8],key=lambda r:r["cores"]),"cores")):
 lines=["\\begin{tabular}{rrrr}","\\toprule",f"{label} & Base ($\\mu$s) & Native ($\\mu$s) & Speedup \\\\","\\midrule"]
 for r in subset:lines.append(f'{r[label]} & {r["cpp_base_us"]:.2f} & {r["cpp_fuse_us"]:.2f} & {r["cpp_paired_speedup"]:.3f}$\\times$ \\\\')
 lines+=["\\bottomrule","\\end{tabular}"];(root/name).write_text("\n".join(lines)+"\n")
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"ps.fonttype":42})
fig,axes=plt.subplots(1,2,figsize=(9,3.4))
for ax,field,title,subset in (
 (axes[0],"batch","64 physical cores",sorted([r for r in rows if r["cores"]==64],key=lambda r:r["batch"])),
 (axes[1],"cores","Batch = 8",sorted([r for r in rows if r["batch"]==8],key=lambda r:r["cores"]))):
 x=[r[field] for r in subset]
 for metric,marker,label in (("cpp_base_us","o","GPU-design Base"),("cpp_fuse_us","s","CPU-native FuseRow1")):
  y=[r[metric] for r in subset];lo=[];hi=[]
  for row,center in zip(subset,y):
   ps=[p for p in pairs if p["cores"]==row["cores"] and p["case"]==f'decode_B{row["batch"]}_cpp']
   vals=[((float(p["A1"])+float(p["A2"]))/2 if metric=="cpp_base_us" else float(p["C"]))*1000 for p in ps]
   lo.append(center-min(vals));hi.append(max(vals)-center)
  ax.errorbar(x,y,yerr=[lo,hi],fmt=marker+"-",capsize=3,label=label)
 ax.set_title(title);ax.set_xlabel("Batch" if field=="batch" else "Physical cores");ax.set_ylabel("C++ kernel latency (µs)")
 ax.set_xticks(x);ax.set_xticklabels(x);ax.set_ylim(bottom=0);ax.grid(alpha=.25)
 if field=="batch":ax.set_xscale("log",base=2);ax.set_xticks(x);ax.set_xticklabels(x)
 ax.legend(frameon=False)
fig.tight_layout()
for ext in ("pdf","png","svg"):fig.savefig(root/f"cpp_kernel_scaling.{ext}",dpi=200,bbox_inches="tight")
svg=root/"cpp_kernel_scaling.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
(root/"plot_manifest.json").write_text(json.dumps({
 "generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "data_sha256":hashlib.sha256((root/"kernel_matrix.csv").read_bytes()).hexdigest(),
 "metric":"Complete cold-data C++ KDA body, projection/flush/bridge excluded","common_projection":"fixed P-worker AMX",
 "software":{"matplotlib":matplotlib.__version__,"python":__import__("platform").python_version()},
 "error_bars":"Range of the three per-pair arm means; not confidence intervals.",
 "files":["cpp_kernel_scaling.pdf","cpp_kernel_scaling.png","cpp_kernel_scaling.svg"]},indent=2)+"\n")
print(json.dumps({"complete":True,"points":len(rows),"pairs":len(pairs)}))
