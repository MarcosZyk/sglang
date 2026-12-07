"""Compact final-policy phase and complete-call deletion contrasts."""
from micro_common import *
sys.path.insert(0,str(R/".cache/research_py"));os.environ["MPLCONFIGDIR"]=str(R/".cache/mpl_final_mechanism_micro")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np,shutil
a=json.loads((O/"MICRO_SUMMARY.json").read_text());assert a["complete"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":9,
                     "xtick.labelsize":7.6,"ytick.labelsize":7.5,"pdf.fonttype":42,"ps.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6})
fig,axes=plt.subplots(1,2,figsize=(6.75,2.08));fig.subplots_adjust(left=.075,right=.995,bottom=.25,top=.74,wspace=.31)
cols=["#527fa9","#4d967d"];ticks=["Row\nresidency","Coefficient\nreuse","Direct\nBF16"]
for ax,metric,rangekey in [(axes[0],"phase_speedup_geomean","phase_ratio_process_range"),
                          (axes[1],"operator_speedup_geomean","operator_ratio_process_range")]:
    for ci,c in enumerate(a["cases"]):
        vals=[e[metric] for e in c["effects"]];ranges=[e[rangekey] for e in c["effects"]];x=np.arange(3)+(ci-.5)*.32
        ax.bar(x,vals,width=.29,color=cols[ci],label=f'B1/{c["case"]["lengths"][0]}',zorder=3)
        ax.errorbar(x,vals,yerr=np.array([[v-r[0],r[1]-v] for v,r in zip(vals,ranges)]).T,
                    fmt="none",ecolor="#25313a",capsize=2,lw=.8,zorder=4)
        for px,v,r in zip(x,vals,ranges):
            ax.text(px,r[1]+(.025 if metric.startswith("phase") else .003),f"{v:.2f}",ha="center",va="bottom",fontsize=7)
    ax.set_xticks(range(3),ticks);ax.set_axisbelow(True);ax.grid(axis="y",alpha=.17,linewidth=.5)
    ax.axhline(1,color="#777",ls="--",lw=.65,zorder=2)
axes[0].set_title("(a) Target phase",loc="left");axes[0].set_ylabel("Disabled / full phase latency")
axes[0].set_ylim(0,2.08);axes[0].set_yticks([0,.5,1,1.5,2])
axes[1].set_title("(b) Complete operator",loc="left");axes[1].set_ylabel("Disabled / full call latency")
axes[1].set_ylim(.95,1.13);axes[1].set_yticks([.95,1,1.05,1.10])
fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc="upper center",bbox_to_anchor=(.53,1.02),frameon=False,fontsize=8)
d=O/"figures";d.mkdir(exist_ok=True)
pdf=d/"final_mechanism_micro.pdf";png=d/"final_mechanism_micro.png"
assert not pdf.exists();fig.savefig(pdf);fig.savefig(png,dpi=210)
target=R/"paper/generated/kda_final_mechanism_micro_20261116.pdf";assert not target.exists();shutil.copy2(pdf,target)
write(O/"FIGURE_RECEIPT.json",{"complete":True,"summary_sha256":sha(O/"MICRO_SUMMARY.json"),"source_sha256":sha(Path(__file__)),
       "matplotlib":matplotlib.__version__,"numpy":np.__version__,"files":{str(p.relative_to(R)):sha(p) for p in [pdf,png,target]},
       "size_inches":[6.75,2.08],"reference":"Selected full C32/v13, same ordinary fixes, chunk and state for every arm.",
       "phase_definition":a["phase_definition"],"complete_definition":"Numeric uninstrumented call, output disposal outside, reset/warmup outside.",
       "uncertainty":"Three-process observed ranges; no synthetic product of the individual ratios."})
print("FINAL MICRO FIGURE",flush=True)
