"""Compact confirmed capacity contrasts; three-process direct ratios only."""
from capacity_common import *
sys.path.insert(0,str(R/".cache/research_py"));os.environ["MPLCONFIGDIR"]=str(R/".cache/mpl_capacity_confirmation")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
a=json.loads((O/"AGGREGATE_round03.json").read_text());assert a["complete"]
lookup={(r["case"]["name"],r["candidate"]["id"]):r for r in a["results"]}
F=O/"figures";F.mkdir(exist_ok=True);assert not (F/"kda_capacity_confirmation_v2.pdf").exists()
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":9,"pdf.fonttype":42,"ps.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(6.75,2.1),gridspec_kw={"width_ratios":[1.25,1]})
left=[("S_H32_P64","C48_S64"),("S_H32_P64","C96_S64"),("S_H32_P64","C176_S64"),("M_H32_P64","C176_S64"),("M_H32_P64","C656_S64")]
right=[("M_H8_P64","C176_S64"),("M_H8_P64","C64_S16"),("M_H8_P64","C176_S16"),("M_H8_P64","C64_S16")]
labels=[["326\nC48","326\nC96","326\nC176","1286\nC176","1286\nC656"],["Chunk\nC176/V64","State\nC64/V16","Both\nC176/V16","AMX\nredesign"]]
for pi,(ax,keys) in enumerate(zip(axes,[left,right])):
    vals=[];errors=[]
    for i,k in enumerate(keys):
        r=lookup[k];metric="anchor_to_amx" if pi==1 and i==3 else "anchor_to_capacity"
        samples=[1/x for x in r["ratios"][metric]["process_values"]];med=statistics.median(samples)
        vals.append(med);errors.append([med-min(samples),max(samples)-med])
    colors=["#5e91b2"]*3+["#315a7d"]*2 if pi==0 else ["#5e91b2"]*3+["#3c906b"]
    ax.bar(np.arange(len(keys)),vals,color=colors,width=.66,zorder=3)
    ax.errorbar(np.arange(len(keys)),vals,yerr=np.asarray(errors).T,fmt="none",ecolor="#25313a",capsize=2,lw=.9,zorder=4)
    ax.axhline(1,color="#6c6c6c",lw=.8,ls="--",zorder=2)
    ax.set_xticks(np.arange(len(keys)),labels[pi]);ax.set_axisbelow(True);ax.grid(axis="y",alpha=.15)
    ax.set_ylabel("Relative latency\n(C64, V64 = 1)")
    for i,v in enumerate(vals):
        annotation=str(lookup[keys[i]]["candidate"]["counts"]["jobs"]["inter-coefficients + inverse"])+" jobs" if pi==0 else ""
        if annotation:ax.text(i,v+errors[i][1]+.08,annotation,ha="center",va="bottom",fontsize=7)
    ax.set_ylim(0,3.05 if pi==0 else 1.28)
axes[0].set_title("(a) Chunk grid: H32, 64 cores",loc="left")
axes[0].set_xlabel("Input tokens and chunk length")
axes[1].set_title("(b) State grid: H8, 64 cores",loc="left")
axes[1].set_xlabel("Parameter-only changes and redesign")
fig.subplots_adjust(left=.085,right=.995,bottom=.29,top=.85,wspace=.36)
for suffix in ["pdf","svg","png"]:fig.savefig(F/("kda_capacity_confirmation_v2."+suffix),dpi=220)
plt.close(fig)
write(F/"FIGURE_V2_RECEIPT.json",{"complete":True,"utc":utc(),"source_sha256":sha(S/"make_figures_v2.py"),"aggregate_sha256":sha(O/"AGGREGATE_round03.json"),
      "scope":"Complete prefill numeric core. Each bar is inverse of the direct within-process C64-anchor ratio; error bars span three accepted fresh processes. AMX bar uses the H8 state-only cohort's direct anchor/redesign ratio.",
      "files":{str(f.relative_to(R)):sha(f) for f in F.glob("kda_capacity_confirmation_v2.*")}})
print("CAPACITY FIGURE",flush=True)
