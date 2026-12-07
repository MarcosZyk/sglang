"""Retain only confirmed same-pointer cache/vector microbenchmarks in the appendix."""
from micro_common import *
sys.path.insert(0,str(R/".cache/research_py"));os.environ["MPLCONFIGDIR"]=str(R/".cache/mpl_final_mechanism_cache")
import csv,shutil,matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
src=R/"reports/kda_system/cache_tuning_20261111/stride_phase.csv"
rows=[{k:float(v) for k,v in r.items()} for r in csv.DictReader(src.open())]
by={(int(r["chunk"]),int(r["value_panel"])):r for r in rows}
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":9,
                     "pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(6.75,1.83));fig.subplots_adjust(left=.075,right=.995,bottom=.25,top=.72,wspace=.33)
cols=["#527fa9","#4d967d","#c68c5b"];widths=[32,64,128]
for ci,C in enumerate([32,64,128]):
    x=np.arange(3)+(ci-1)*.23
    ratios=[by[C,w]["dense_phase_ms"]/by[C,128]["dense_phase_ms"] for w in widths]
    axes[0].bar(x,ratios,.215,color=cols[ci],label=f"C{C}")
    vals=[by[C,w]["padding_ratio"] for w in widths]
    axes[1].bar(x,vals,.215,color=cols[ci])
    axes[1].errorbar(x,vals,yerr=np.array([[v-by[C,w]["ratio_min"],by[C,w]["ratio_max"]-v] for w,v in zip(widths,vals)]).T,
                     fmt="none",ecolor="#25313a",capsize=1.8,lw=.8)
for ax in axes:
    ax.set_xticks(range(3),widths);ax.set_xlabel("Value coordinates in the register panel")
    ax.axhline(1,color="#777",ls="--",lw=.65);ax.set_axisbelow(True);ax.grid(axis="y",alpha=.16)
axes[0].set_title("(a) Register-panel width",loc="left");axes[0].set_ylabel("Dense latency / width128");axes[0].set_ylim(0,1.38)
axes[1].set_title("(b) Row-stride intervention",loc="left");axes[1].set_ylabel("Dense / padded latency");axes[1].set_ylim(.8,1.17)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc="upper center",bbox_to_anchor=(.53,1.03),frameon=False,fontsize=8)
D=O/"figures";D.mkdir(exist_ok=True)
pdf=D/"cache_vector_validation.pdf";png=D/"cache_vector_validation.png";assert not pdf.exists()
fig.savefig(pdf);fig.savefig(png,dpi=210)
target=R/"paper/generated/kda_cache_vector_validation_20261116.pdf";assert not target.exists();shutil.copy2(pdf,target)
write(O/"CACHE_FIGURE_RECEIPT.json",{"complete":True,"source_sha256":sha(Path(__file__)),"input_csv_sha256":sha(src),
      "layout_plan_sha256":sha(R/"reports/kda_system/cache_tuning_20261111/layout_phase/plan.json"),
      "files":{str(p.relative_to(R)):sha(p) for p in [pdf,png,target]},
      "scope":"Existing confirmed same-pointer solve data: 64 repetitions/call, three fresh processes; allocation/normalization/coefficient preparation excluded. Panel(a) uses median dense latencies, panel(b) includes process stride-ratio ranges. Single-process C64 design screen omitted."})
print("CACHE/VECTOR VALIDATION FIGURE",flush=True)
