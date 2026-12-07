"""Compact vector figure: additive wall breakdown and same-C64 numeric bridge."""
from common_breakdown import *
sys.path.insert(0,str(R/".cache/research_py"));os.environ["MPLCONFIGDIR"]=str(R/".cache/mpl_tuned_amx_breakdown")
import numpy as np,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
summary=json.loads((O/"BREAKDOWN_SUMMARY.json").read_text());assert summary["complete"]
cases=summary["cases"];keys=summary["groups"]
colors={"prepare":"#88a9c8","correction":"#d58964","state_readout":"#76ad94","runtime_other":"#d8d8d8"}
labels={"prepare":"Normalize/gates","correction":"Coefficients/corrections","state_readout":"State/readout","runtime_other":"Remaining runtime"}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":8.5,"axes.labelsize":8,
                     "xtick.labelsize":7.4,"ytick.labelsize":7.4,"pdf.fonttype":42,"ps.fonttype":42,
                     "axes.linewidth":.6})
fig,axes=plt.subplots(1,2,figsize=(7.0,2.40),gridspec_kw={"width_ratios":[2.0,1.0]})
fig.subplots_adjust(left=.071,right=.996,bottom=.22,top=.76,wspace=.32)
ax=axes[0];centers=np.arange(len(cases));width=.31
for tag,offset,field,profilefield in [("G",-.18,"normalized_gpu_groups","gpu_profile"),("A",.18,"normalized_amx_groups","amx_profile")]:
    bottom=np.zeros(len(cases))
    for k in keys:
        v=np.array([c[field][k] for c in cases])
        ax.bar(centers+offset,v,width,bottom=bottom,color=colors[k],edgecolor="white",linewidth=.35)
        bottom+=v
    for i,c in enumerate(cases):
        vals=[p[profilefield]["total_ms"]/p["gpu_profile"]["total_ms"] for p in c["processes"]]
        ax.errorbar(centers[i]+offset,bottom[i],yerr=[[max(0.,bottom[i]-min(vals))],[max(0.,max(vals)-bottom[i])]],
                    fmt="none",ecolor="#303030",elinewidth=.7,capsize=1.8)
        ax.text(centers[i]+offset,bottom[i]+.032,tag,ha="center",va="bottom",fontsize=7)
ax.set_xticks(centers,["326\nB1","1286\nB1","6843\nB1","Equal\nB4","Unequal\nB4"])
ax.set_ylim(0,1.145);ax.set_yticks([0,.25,.5,.75,1.0]);ax.set_ylabel("Profile latency / tuned GPU-flow")
ax.set_title("(a) Additive execution breakdown",loc="left",pad=7)
ax.axhline(1,color="#666",linestyle="--",linewidth=.55,zorder=0)
ax.grid(axis="y",color="#dedede",linewidth=.45,zorder=0);ax.set_axisbelow(True)
ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
ax=axes[1];bridge=[c for c in cases if "amx_C64_numeric_ms" in c]
cols=["#b7b7b7","#577fa9","#4b967e"]
for ci,c in enumerate(bridge):
    procs=c["processes"]
    for bi,(tag,key) in enumerate([("G64","gpu_numeric_ms"),("A64","amx_C64_numeric_ms"),("A32","amx_numeric_ms")]):
        vs=[p[key]/p["gpu_numeric_ms"] for p in procs];mean=statistics.mean(vs);x=ci+(bi-1)*.25
        ax.bar(x,mean,.215,color=cols[bi],edgecolor="white",linewidth=.35)
        ax.errorbar(x,mean,yerr=[[mean-min(vs)],[max(vs)-mean]],fmt="none",ecolor="#303030",elinewidth=.7,capsize=1.8)
        ax.text(x,mean+.047,tag,ha="center",va="bottom",fontsize=6.6)
ax.set_xticks(range(len(bridge)),["1286\nB1","6843\nB1"]);ax.set_ylim(0,1.145)
ax.set_yticks([0,.25,.5,.75,1.0]);ax.set_ylabel("Numeric latency / GPU C64")
ax.set_title("(b) Same-C64 flow control",loc="left",pad=7)
ax.grid(axis="y",color="#dedede",linewidth=.45);ax.set_axisbelow(True)
ax.axhline(1,color="#666",linestyle="--",linewidth=.55,zorder=0)
ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False)
fig.legend(handles=[Patch(facecolor=colors[k],label=labels[k]) for k in keys],
           loc="upper center",bbox_to_anchor=(.52,1.005),ncol=4,frameon=False,
           fontsize=7.3,handlelength=1.25,columnspacing=1.2)
dest=O/"figures";dest.mkdir(exist_ok=True)
pdf=dest/"tuned_amx_breakdown.pdf";png=dest/"tuned_amx_breakdown.png"
fig.savefig(pdf);fig.savefig(png,dpi=190)
import shutil
target=R/"paper/generated/kda_tuned_amx_breakdown_20261116.pdf"
assert not target.exists();shutil.copy2(pdf,target)
write(O/"FIGURE_RECEIPT.json",{"complete":True,"summary_sha256":sha(O/"BREAKDOWN_SUMMARY.json"),
                             "source_sha256":sha(Path(__file__)),"files":{str(p.relative_to(R)):sha(p) for p in [pdf,png,target]},
                             "size_inches":[7.0,2.4],"left_scope":"Observer stage wall; one AMX critical-worker vector.",
                             "right_scope":"Uninstrumented numeric same-C64 control; both panels show three-process ranges."})
print("FIGURE",str(pdf.relative_to(R)),flush=True)
