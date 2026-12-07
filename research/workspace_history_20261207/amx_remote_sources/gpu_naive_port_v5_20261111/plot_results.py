"""Compact standalone plot of the frozen operator results."""
from pathlib import Path
import datetime,hashlib,json,os,sys
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v5_20261111";O=R/"reports/kda_system/gpu_naive_port_v5_20261111/benchmark"
sys.path.insert(0,str(R/".cache/research_py"));os.environ["MPLCONFIGDIR"]=str(R/".cache/mpl_gpu_naive_port_v5")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
analysis_path=O/"analysis.json";a=json.loads(analysis_path.read_text());assert a["complete"] and a["all_main64_prefill_controls_passed"]
main={x["case"]:x for x in a["cells"] if x["cores"]==64}
plt.rcParams.update({"font.size":8,"axes.labelsize":8,"axes.titlesize":9,"legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,"pdf.fonttype":42,"ps.fonttype":42,"hatch.linewidth":.6})
fig,axes=plt.subplots(1,2,figsize=(6.45,2.02),gridspec_kw={"width_ratios":[1.75,1]})
fig.subplots_adjust(left=.075,right=.987,bottom=.245,top=.865,wspace=.3)
xs=[main[n] for n in ["S_B1","M_B1","L_B1","M_B4_equal","M_B4_ragged"]];p=np.arange(len(xs));width=.35
for offset,label,color in [(-width/2,"amx_C64","#4C78A8"),(width/2,"amx_C32","#E6952E")]:
 axes[0].bar(p+offset,[x["variants"][label]["speedup"] for x in xs],width,color=color,label="C64" if label=="amx_C64" else "C32")
axes[0].set_xticks(p,["B1\n326","B1\n1,286","B1\n6,843","B4\nequal","B4\nragged"])
axes[0].set_title("(a) Prefill",pad=5);axes[0].set_ylabel("Speedup over CPU port");axes[0].set_ylim(0,2.95);axes[0].legend(loc="upper right",frameon=False,ncol=2,handlelength=1,columnspacing=.8)
xs=[main[n] for n in ["decode_B1","decode_B4","decode_B8"]];p=np.arange(len(xs))
for i,x in enumerate(xs):
 accepted=x["accepted_relative_comparison"]
 bar=axes[1].bar(i,x["variants"]["amx_C64"]["speedup"],width=.57,color="#4C78A8" if accepted else "#B9BDC2",edgecolor="white" if accepted else "#6C7278",linewidth=.55)
 if not accepted:bar[0].set_hatch("///")
axes[1].set_xticks(p,["B1","B4","B8"]);axes[1].set_title("(b) Decode, C64 arm",pad=5);axes[1].set_ylim(0,1.55)
axes[1].legend(handles=[Patch(facecolor="#B9BDC2",edgecolor="#6C7278",hatch="///",label="A/A unresolved")],loc="upper left",frameon=False,handlelength=1.2)
for ax in axes:
 ax.axhline(1,color="#555555",lw=.7,ls="--");ax.grid(axis="y",alpha=.16,lw=.6);ax.set_axisbelow(True);ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False);ax.tick_params(axis="x",length=0)
fig.text(.075,.02,"64 cores; H=32, D=128. Dashed line: CPU-port reference. Hatched results fail the 5% A/A gate.",fontsize=7,color="#555555")
outputs=[O/"operator_comparison.pdf",O/"operator_comparison.png"]
fig.savefig(outputs[0]);fig.savefig(outputs[1],dpi=180);plt.close(fig)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),analysis_sha256=sha(analysis_path),plot_source_sha256=sha(Path(__file__)),matplotlib=matplotlib.__version__,numpy=np.__version__,isolated_dependencies=".cache/research_py",outputs={str(p.relative_to(R)):sha(p) for p in outputs},scope="Figure generated from final operator analysis; no kernel timing or measured Torch environment was changed")
(O/"PLOT_RECEIPT.json").write_text(json.dumps(record,indent=2)+"\n");print("COMPACT OPERATOR FIGURE",record,flush=True)
