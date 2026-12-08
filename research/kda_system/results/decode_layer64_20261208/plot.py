"""Paper figure from the accepted layer export. Docker only; no performance sampling."""
from pathlib import Path
import csv,hashlib,json
assert Path("/.dockerenv").exists()
root=Path(__file__).resolve().parent
data=json.loads((root/"layer_batches.json").read_text());assert data["complete"]
assert json.loads((root/"verification.json").read_text())["publication_accepted"]
rows=data["rows"]
with (root/"layer_pairs.csv").open() as f:pairs=list(csv.DictReader(f))
import matplotlib;matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"ps.fonttype":42})
fig,axes=plt.subplots(1,2,figsize=(9,3.4))
x=[r["batch"] for r in rows]
for ax in axes:
 ax.set_xscale("log",base=2);ax.set_xticks(x);ax.set_xticklabels(x)
 ax.set_xlabel("Batch");ax.grid(alpha=.25)
for field,pkey,marker,label in (("kernel_paired_speedup","kernel_speedup","o","KDA C++ kernel"),
 ("layer_paired_speedup","layer_speedup","s","Complete decoder layer")):
 y=[r[field] for r in rows];lo=[];hi=[]
 for row,center in zip(rows,y):
  vals=[float(p[pkey]) for p in pairs if int(p["batch"])==row["batch"]]
  lo.append(center-min(vals));hi.append(max(vals)-center)
 axes[0].errorbar(x,y,yerr=[lo,hi],fmt=marker+"-",capsize=3,label=label)
axes[0].axhline(1,color="gray",linestyle="--",linewidth=1)
axes[0].set_title("64 physical cores");axes[0].set_ylabel("Paired speedup (Base / Native)")
axes[0].legend(frameon=False)
for field,marker,label in (("base_kernel_fraction_pct","o","Base"),("native_kernel_fraction_pct","s","Native")):
 axes[1].plot(x,[r[field] for r in rows],marker+"-",label=label)
axes[1].set_title("KDA kernel share of decoder layer");axes[1].set_ylabel("C++ kernel / layer (%)")
axes[1].set_ylim(bottom=0);axes[1].legend(frameon=False)
fig.tight_layout()
for ext in ("pdf","png","svg"):fig.savefig(root/f"decode_layer_scaling.{ext}",dpi=200,bbox_inches="tight")
svg=root/"decode_layer_scaling.svg";svg.write_text("\n".join(l.rstrip() for l in svg.read_text().splitlines())+"\n")
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(root/"plot_manifest.json").write_text(json.dumps({"generator_sha256":sha(Path(__file__)),
 "data_sha256":sha(root/"layer_batches.csv"),"pairs_sha256":sha(root/"layer_pairs.csv"),
 "matplotlib":matplotlib.__version__,"layer_metric":"Complete layer minus full explicit cache hook; cold_all preserved",
 "error_bars":"Min-max of 3 paired ratios; not confidence intervals",
 "files":["decode_layer_scaling.pdf","decode_layer_scaling.png","decode_layer_scaling.svg"]},indent=2)+"\n")
print("LAYER_FIGURE_COMPLETE",flush=True)
