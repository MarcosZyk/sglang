"""Compact figures from accepted complete-core and same-pointer measurements."""
from pathlib import Path
import os,sys,json,hashlib,statistics
assert Path("/.dockerenv").exists()
R=Path("/workspace");O=R/"reports/kda_system/cache_tuning_20261111";G=R/"paper/generated";P=O/"paper_revision";V=P/"figures"
V.mkdir(parents=True,exist_ok=True);G.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(R/".cache/research_py"));os.environ["MPLCONFIGDIR"]=str(R/".cache/mpl_cache_tuning")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
a=json.loads((O/"AGGREGATE.json").read_text());assert a["complete"]
for name,h in a["evidence_hashes"].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":8.3,"legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,"pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none","axes.linewidth":.65})
receipts=[];blue="#4C78A8";orange="#E6952E"
def save(fig,name):
 paths=[G/(name+".pdf"),G/(name+".svg"),V/(name+".png")]
 for p in paths:fig.savefig(p,dpi=190 if p.suffix==".png" else None)
 receipts.append(dict(name=name,files={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}));plt.close(fig)
def clean(ax):
 ax.spines["top"].set_visible(False);ax.spines["right"].set_visible(False);ax.grid(axis="y",alpha=.16,lw=.5);ax.set_axisbelow(True);ax.tick_params(axis="x",length=0)
main=a["primary"]
fig,axes=plt.subplots(1,2,figsize=(6.55,2.05),gridspec_kw={"width_ratios":[1.6,1]})
fig.subplots_adjust(left=.078,right=.985,bottom=.235,top=.86,wspace=.30)
xx=np.arange(5);width=.34
for offset,key,label,color in [(-width/2,"GPU_to_tuned_C64","AMX C64",blue),(width/2,"GPU_to_selected","AMX C32",orange)]:
 ys=[x["ratios"][key]["median"] for x in main];low=[y-x["ratios"][key]["min"] for y,x in zip(ys,main)];high=[x["ratios"][key]["max"]-y for y,x in zip(ys,main)]
 axes[0].bar(xx+offset,ys,width,color=color,label=label,yerr=np.array([low,high]),capsize=1.6,error_kw={"lw":.6,"capthick":.6})
axes[0].set_xticks(xx,["B1\n326","B1\n1,286","B1\n6,843","B4\nequal","B4\nunequal"])
axes[0].set_title("(a) Complete KDA prefill, 64 cores",pad=5);axes[0].set_ylabel("CPU-port / AMX latency")
axes[0].set_ylim(0,max(x["ratios"]["GPU_to_selected"]["max"] for x in main)*1.17);axes[0].legend(frameon=False,ncol=2,loc="upper right",handlelength=1,columnspacing=.8)
axes[0].axhline(1,color="#666666",ls="--",lw=.7)
scale=sorted([x for x in a["all_cells"] if x["case"]["name"]=="M_B4_ragged"],key=lambda x:x["cores"])
for key,label,color,marker in [("tuned_C64","AMX C64",blue,"o"),("selected_C32","AMX C32",orange,"s")]:
 ys=[x["latency_ms"][key] for x in scale]
 lows=[y-min(p["values"][key] for p in x["processes"]) for y,x in zip(ys,scale)]
 highs=[max(p["values"][key] for p in x["processes"])-y for y,x in zip(ys,scale)]
 axes[1].errorbar([x["cores"] for x in scale],ys,yerr=[lows,highs],color=color,label=label,marker=marker,markersize=3.7,lw=1.05,capsize=1.5,elinewidth=.6)
axes[1].set_title("(b) Unequal B4: worker scaling",pad=5);axes[1].set_xlabel("Balanced physical cores");axes[1].set_ylabel("Complete KDA latency (ms)")
axes[1].set_xticks([32,48,64,80,96]);axes[1].set_ylim(0,max(x["latency_ms"]["tuned_C64"] for x in scale)*1.2)
for ax in axes:clean(ax)
save(fig,"kda_complete_evaluation")
fig,axes=plt.subplots(1,3,figsize=(6.55,2.1),gridspec_kw={"width_ratios":[1.2,1,1]})
fig.subplots_adjust(left=.071,right=.987,bottom=.26,top=.81,wspace=.46)
screen=a["exploratory_screen"];variants=[1,4,8,13];xx=np.arange(4);width=.34
for j,row in enumerate(screen):
 v=row["latency_ms"];ys=[v["cache_v0_C64"]/v[f"cache_v{variant}_C64"] for variant in variants]
 axes[0].bar(xx+(j-.5)*width,ys,width,color=blue if j==0 else orange,label="B1/1,286" if j==0 else "B1/6,843")
axes[0].set_xticks(xx,["row","coeff.","input","all"]);axes[0].set_title("(a) C64 component screen",pad=7);axes[0].set_ylabel("Control / tuned latency")
axes[0].set_ylim(.9,1.33);axes[0].axhline(1,color="#666666",ls="--",lw=.65);axes[0].legend(frameon=False,loc="upper left",handlelength=.9,fontsize=6.6)
clean(axes[0])
stride={(x["chunk"],x["value_panel"]):x for x in a["phase_stride_summary"]}
Cs=[32,64,128];Ws=[32,64,128]
panel=np.array([[stride[(C,w)]["dense_phase_ms"]/stride[(C,128)]["dense_phase_ms"] for w in Ws] for C in Cs])
padding=np.array([[stride[(C,w)]["padding_ratio"] for w in Ws] for C in Cs])
for ax,values,title,label in [(axes[1],panel,"(b) Smaller value panels","Latency / width128"),(axes[2],padding,"(c) Row padding","Dense / padded latency")]:
 norm=TwoSlopeNorm(vmin=.80,vcenter=1,vmax=1.30)
 ax.imshow(values,cmap="RdBu_r" if ax is axes[1] else "RdBu",norm=norm,aspect="auto")
 for i in range(3):
  for j in range(3):ax.text(j,i,f"{values[i,j]:.2f}",ha="center",va="center",fontsize=8,color="#22303A")
 ax.set_xticks(range(3),Ws);ax.set_yticks(range(3),Cs);ax.set_xlabel("Value panel width");ax.set_ylabel("Token chunk");ax.set_title(title,pad=21)
 ax.text(.5,1.07,label,ha="center",transform=ax.transAxes,fontsize=6.9,color="#52606B")
 ax.tick_params(length=0);ax.set_xticks(np.arange(-.5,3,1),minor=True);ax.set_yticks(np.arange(-.5,3,1),minor=True);ax.grid(which="minor",color="white",lw=1.2);ax.tick_params(which="minor",length=0)
save(fig,"kda_cache_tuning")
fig,ax=plt.subplots(figsize=(3.25,1.95));fig.subplots_adjust(left=.16,right=.98,bottom=.26,top=.86)
for row,color,marker in zip(screen,[blue,orange],["o","s"]):
 v=row["latency_ms"];ys=[v[f"cache_v0_C{C}"]/v["cache_v0_C32"] for C in [16,32,64,128]]
 ax.plot([0,1,2,3],ys,color=color,marker=marker,lw=1.05,ms=3.5,label="B1/1,286" if row["case"]["name"]=="M_B1" else "B1/6,843")
ax.set_xticks(range(4),[16,32,64,128]);ax.set_xlabel("Token chunk size");ax.set_ylabel("Latency / C32 control");ax.set_title("State work vs token-pair work",pad=5)
ax.axhline(1,color="#777777",lw=.65,ls="--");ax.legend(frameon=False,fontsize=6.9);clean(ax)
save(fig,"kda_cache_chunk_search")
rec=dict(complete=True,aggregate_sha256=hashlib.sha256((O/"AGGREGATE.json").read_bytes()).hexdigest(),
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),figures=receipts)
(P/"FIGURES.json").write_text(json.dumps(rec,indent=2)+"\n");print("COMPACT CACHE FIGURES",len(receipts),flush=True)
