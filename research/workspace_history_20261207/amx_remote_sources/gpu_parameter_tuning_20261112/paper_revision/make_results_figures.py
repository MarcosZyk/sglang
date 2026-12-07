"""Compact three-level comparison: relative prefill and raw worker scaling."""
from pathlib import Path
import os,sys,json,hashlib,statistics
assert Path("/.dockerenv").exists()
R=Path("/workspace");O=R/"reports/kda_system/gpu_parameter_tuning_20261112";G=R/"paper/generated";P=O/"paper_revision";V=P/"figures"
V.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(R/".cache/research_py"));os.environ["MPLCONFIGDIR"]=str(R/".cache/mpl_parameter_baseline")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
a=json.loads((O/"AGGREGATE.json").read_text());assert a["complete"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name,h in a["evidence_hashes"].items():assert sha(R/name)==h,name
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":8.3,"legend.fontsize":6.8,"xtick.labelsize":7,"ytick.labelsize":7,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none","axes.linewidth":.65})
blue="#4C78A8";orange="#E6952E";gray="#A5ADB5"
def clean(ax):
    ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
    ax.grid(axis="y",alpha=.16,lw=.5);ax.set_axisbelow(True);ax.tick_params(axis="x",length=0)
def pair(row,arm):return statistics.median(row["variants"][arm+"_"+x]["median_ms"] for x in ["A","B"])
main=a["primary"]
fig,axes=plt.subplots(1,2,figsize=(6.55,2.16),gridspec_kw={"width_ratios":[1.6,1]})
fig.subplots_adjust(left=.079,right=.985,bottom=.245,top=.78,wspace=.34)
xx=np.arange(5);w=.24
for offset,arm,label,color in [(-w,"default","Default port",gray),(0,"tuned","Tuned port",blue),(w,"amx","AMX redesign",orange)]:
    ys=[];low=[];high=[]
    for x in main:
        if arm=="default":
            p=x["ratios"]["default_to_tuned"];y=p["median"];lo=p["min"];hi=p["max"]
        elif arm=="tuned":y=lo=hi=1.
        else:
            p=x["ratios"]["tuned_to_amx"];y=1/p["median"];lo=1/p["max"];hi=1/p["min"]
        ys.append(y);low.append(y-lo);high.append(hi-y)
    axes[0].bar(xx+offset,ys,w,color=color,label=label,yerr=np.array([low,high]),capsize=1.5,error_kw={"lw":.55,"capthick":.55})
axes[0].set_xticks(xx,["B1\n326","B1\n1,286","B1\n6,843","B4\nequal","B4\nunequal"])
axes[0].set_title("(a) Complete KDA prefill, 64 cores",pad=26)
axes[0].set_ylabel("Latency / tuned port")
axes[0].set_ylim(0,1.28);axes[0].axhline(1,color="#666666",ls="--",lw=.6)
axes[0].legend(frameon=False,ncol=3,loc="lower left",bbox_to_anchor=(0,1.035),borderaxespad=0,handlelength=1.,columnspacing=.8)
scale=sorted([x for x in a["cells"] if x["case"]["name"]=="M_B4_ragged"],key=lambda x:x["cores"])
for arm,label,color,marker in [("tuned","Tuned port",blue,"o"),("amx","AMX redesign",orange,"s")]:
    ys=[x["latency_ms"][arm] for x in scale]
    lows=[y-min(pair(p["row"],arm) for p in x["processes"]) for y,x in zip(ys,scale)]
    highs=[max(pair(p["row"],arm) for p in x["processes"])-y for y,x in zip(ys,scale)]
    axes[1].errorbar([x["cores"] for x in scale],ys,yerr=[lows,highs],color=color,label=label,marker=marker,markersize=3.6,lw=1.05,capsize=1.5,elinewidth=.6)
axes[1].set_title("(b) Unequal B4: worker scaling",pad=26)
axes[1].set_xlabel("Balanced physical cores");axes[1].set_ylabel("KDA latency (ms)")
axes[1].set_xticks([32,48,64,80,96]);axes[1].set_ylim(0,44)
axes[1].legend(frameon=False,ncol=2,loc="lower left",bbox_to_anchor=(0,1.035),borderaxespad=0,handlelength=1.,columnspacing=.8,fontsize=6.5)
for ax in axes:clean(ax)
paths=[G/"kda_parameter_evaluation.pdf",G/"kda_parameter_evaluation.svg",V/"kda_parameter_evaluation.png"]
for p in paths:fig.savefig(p,dpi=190 if p.suffix==".png" else None)
plt.close(fig)
receipt={"complete":True,"aggregate_sha256":sha(O/"AGGREGATE.json"),"source_sha256":sha(Path(__file__)),"figures":[{"name":"kda_parameter_evaluation","files":{str(p.relative_to(R)):sha(p) for p in paths}}],"relative_plot":"Default/tuned, tuned/tuned=1, and inverse(tuned/AMX); each derived from same-process ratios. Raw scaling has independent latency medians."}
(P/"FIGURES.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("COMPACT THREE-LEVEL FIGURE",flush=True)
