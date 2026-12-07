"""Standalone paper figures, drawn only from completed paired evidence."""
from pathlib import Path
import json,math
assert Path("/.dockerenv").exists()
import sys
sys.path.insert(0,"/workspace/.cache/prefill_paper_plot_deps")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
DEST=ROOT/"reports/kda_system/prefill_paper_20261203"
d=json.loads((DEST/"summary.json").read_text());assert d["complete"]
figdir=DEST/"figures";figdir.mkdir(exist_ok=True)
metrics=[("prefill_kernel_ms","KDA recurrence kernel"),("prefill_layer_ms","Decoder layer 1"),("model_prefill_ms","Full model prefill")]
lengths=d["config"]["lengths"];x=[L/1024 for L in lengths]
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42})
def pick(base,cand,metric):
 return [next(r for r in d["rows"] if r["length"]==L and r["baseline"]==base and r["candidate"]==cand and r["metric"]==metric) for L in lengths]
def prepare(ax,title):
 ax.set_xscale("log",base=2);ax.set_xticks(x,[str(int(v)) for v in x]);ax.set_xlabel("Input length (Ki tokens)")
 ax.set_title(title);ax.grid(axis="y",alpha=.2);ax.axhline(1,color=".5",lw=.7,ls=":")
def draw_ratio(ax,rows,label,color,style="-"):
 y=[r["speedup"] for r in rows]
 ax.plot(x,y,color=color,ls=style,lw=1.3,label=label)
 for xx,yy,r in zip(x,y,rows):
  ax.errorbar(xx,yy,yerr=[[max(0.,yy-r["process_min"])],[max(0.,r["process_max"]-yy)]],color=color,capsize=2,lw=.8,
   marker="o",ms=4,mfc=color if r["aa_pass"] else "white",mec=color)
def save(fig,name):
 fig.savefig(figdir/(name+".pdf"),bbox_inches="tight")
 fig.savefig(figdir/(name+".svg"),bbox_inches="tight")
 fig.savefig(figdir/(name+".png"),dpi=300,bbox_inches="tight")
 plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(10.8,2.7))
for ax,(metric,title) in zip(axes,metrics):
 prepare(ax,title);draw_ratio(ax,pick("G","S3",metric),"S3 vs GPU-flow CPU","#2369a1")
 ax.set_ylabel("Paired speedup")
fig.text(.5,-.03,"S3 vs G (GPU-flow CPU). 64 physical cores, B=1. Bars: range across 3 model loads. Hollow: max A/A > 5%.",ha="center",fontsize=8)
fig.tight_layout();save(fig,"prefill_speedup")
fig,axes=plt.subplots(1,3,figsize=(10.8,2.7))
for ax,(metric,title) in zip(axes,metrics):
 rows=pick("G","S3",metric)
 ax.set_xscale("log",base=2);ax.set_yscale("log");ax.set_xticks(x,[str(int(v)) for v in x])
 ax.plot(x,[r["baseline_ms"] for r in rows],"o-",color="#777777",label="G: GPU-flow CPU")
 ax.plot(x,[r["candidate_ms"] for r in rows],"s-",color="#2369a1",label="S3: AMX head/value")
 ax.set_title(title);ax.set_xlabel("Input length (Ki tokens)");ax.set_ylabel("Latency (ms)");ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.text(.5,-.03,"64 physical cores, B=1. Displayed latencies: median of per-load paired medians.",ha="center",fontsize=8)
fig.tight_layout();save(fig,"prefill_latency")
fig,axes=plt.subplots(1,3,figsize=(11.2,3.0))
contrasts=[("G","S1","Step 1: serial head/C32","#2369a1","-"),
           ("S1","S2","Step 2: window W8","#d17a20","-"),
           ("S2","S3","Step 3: value workers=2","#358754","-"),
           ("G","S3","Direct total","#222222","--")]
for ax,(metric,title) in zip(axes,metrics):
 prepare(ax,title)
 for base,cand,label,color,style in contrasts:draw_ratio(ax,pick(base,cand,metric),label,color,style)
 ax.set_ylabel("Paired speedup vs own baseline")
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,-.02),ncol=4,frameon=False,fontsize=8)
fig.text(.5,-.12,"64 physical cores, B=1. Bars: range across 3 loads; hollow: max A/A > 5%. C64 controls: ablation.csv.",ha="center",fontsize=8)
fig.tight_layout();save(fig,"prefill_ablation")
print("PAPER_FIGURES_COMPLETE",figdir,flush=True)
