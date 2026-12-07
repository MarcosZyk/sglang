"""Pictorial figures for the reader-oriented KDA manuscript.
Run inside the existing Docker environment; no experiment sources are touched.
"""
import os, sys, json, hashlib
from pathlib import Path
sys.path.insert(0, "/workspace/.cache/research_py")
os.environ.setdefault("MPLCONFIGDIR", "/workspace/.cache/mpl_paper_explainer")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
from matplotlib import colors
import numpy as np

ROOT=Path("/workspace")
OUT=ROOT/"paper/generated"
PREVIEW=ROOT/"reports/paper_explainer_20261111/figures"
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family":"DejaVu Sans", "font.size":8, "mathtext.fontset":"dejavusans",
    "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none",
    "axes.linewidth":.7, "savefig.facecolor":"white",
})
C={"q":"#8465AC","k":"#337FAF","v":"#D99236","s":"#338774",
   "d":"#C8515C","a":"#7C8791","ink":"#25303A","muted":"#63717B",
   "bg":"#F2F4F6","edge":"#A8B1B9"}
receipts=[]

def canvas(w,h,xmax,ymax):
    fig,ax=plt.subplots(figsize=(w,h))
    fig.subplots_adjust(left=.008,right=.992,bottom=.01,top=.99)
    ax.set(xlim=(0,xmax), ylim=(0,ymax)); ax.axis("off")
    return fig,ax

def txt(ax,x,y,s,size=8,ha="center",color=None,weight=None,**kw):
    return ax.text(x,y,s,fontsize=size,ha=ha,va="center",
                   color=color or C["ink"],fontweight=weight,**kw)

def arr(ax,x1,y1,x2,y2,color=None,ls="-",width=.85,rad=0,style="-|>"):
    p=FancyArrowPatch((x1,y1),(x2,y2),arrowstyle=style,
                      mutation_scale=7.5,linewidth=width,color=color or C["muted"],
                      linestyle=ls,connectionstyle=f"arc3,rad={rad}",
                      shrinkA=1.5,shrinkB=1.5)
    ax.add_patch(p);return p

def mat(ax,x,y,w,h,kind="s",rows=4,cols=4,tri=False,alpha=1,label=None,
        highlight=False):
    base=colors.to_rgb(C[kind])
    for i in range(rows):
        for j in range(cols):
            if tri and j>i:
                fc="#FAFBFC";aa=1
            else:
                light=.50+.10*((i+2*j)%3)
                if highlight and j%2==0: light=.22
                fc=tuple(v+(1-v)*light for v in base);aa=alpha
            ax.add_patch(Rectangle((x+j*w/cols,y+(rows-i-1)*h/rows),
                w/cols,h/rows,facecolor=fc,edgecolor="white",
                linewidth=.45,alpha=aa))
    ax.add_patch(Rectangle((x,y),w,h,facecolor="none",edgecolor=C[kind],
                          linewidth=.8,alpha=alpha))
    if label:txt(ax,x+w/2,y+h+.25,label,7.7,color=C[kind])

def vec(ax,x,y,w,h,kind="q",n=6,vertical=False,label=None,alpha=1):
    mat(ax,x,y,w,h,kind,rows=n if vertical else 1,
        cols=1 if vertical else n,alpha=alpha)
    if label:txt(ax,x+w/2,y+h+.27,label,7.7,color=C[kind])

def region(ax,x,y,w,h,dashed=True,fc=None,edge=None):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fc or "none",
        edgecolor=edge or C["edge"],linewidth=.8,
        linestyle=(0,(3,2)) if dashed else "-"))

def plus(ax,x,y,s="+",radius=.18):
    ax.add_patch(Circle((x,y),radius,facecolor="white",
                       edgecolor=C["muted"],linewidth=.7))
    txt(ax,x,y,s,8)

def save(fig,name,scope):
    paths=[]
    for suffix in ("pdf","svg"):
        path=OUT/(name+"."+suffix);fig.savefig(path)
        paths.append(path)
    preview=PREVIEW/(name+".png");fig.savefig(preview,dpi=220);paths.append(preview)
    receipts.append({"name":name,"scope":scope,"files":{
        str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths}})
    plt.close(fig)

# Figure 1: history, associative memory, and KDA feedback.
fig,ax=canvas(6.55,3.18,20,10.2)
txt(ax,.25,9.8,"(a) Causal self-attention",8.7,ha="left",weight="bold")
txt(ax,10.25,9.8,"(b) Factorizable attention",8.7,ha="left",weight="bold")
ax.plot([9.95,9.95],[5.05,10.05],color="#D8DDE1",lw=.7)
# Historical rows: increasing history is visible rather than described in boxes.
mat(ax,.55,6.35,1.35,2.25,"k",rows=6,cols=4,label=r"$K_{1:t}$")
mat(ax,6.25,6.35,1.35,2.25,"v",rows=6,cols=4,label=r"$V_{1:t}$")
for x in (.55,6.25):
    region(ax,x,5.94,1.35,.30,edge=C["k"] if x<1 else C["v"])

vec(ax,2.45,8.86,1.25,.38,"q",label=r"$q_t$")
arr(ax,1.95,7.5,3.38,7.5);arr(ax,3.08,8.77,3.76,8.60)
vec(ax,3.6,6.40,.32,2.15,"q",n=6,vertical=True)
txt(ax,4.22,7.48,"softmax scores",7.2,rotation=90)
arr(ax,3.98,7.48,5.12,7.48)
txt(ax,5.50,7.48,r"$\sum$",15)
arr(ax,6.17,7.48,5.88,7.48)
arr(ax,5.48,7.10,5.48,6.08)
vec(ax,4.85,5.49,1.27,.38,"q",label=r"$o_t$")
txt(ax,2.85,5.26,"KV history grows with context",7.5,color=C["muted"])
# Associative matrix and query readout.
vec(ax,10.65,8.10,1.15,.38,"k",label=r"$\phi(k_t)^\top$")
vec(ax,10.77,6.16,.32,1.30,"v",n=4,vertical=True,label=r"$v_t$")
mat(ax,12.00,6.77,1.28,1.28,"s",rows=4,cols=4)
txt(ax,12.64,6.22,r"$v_t\phi(k_t)^\top$",7.6)
mat(ax,13.36,8.55,.64,.64,"s",rows=3,cols=3)
txt(ax,13.68,9.43,r"$S_{t-1}^{\rm lin}$",7.8,color=C["s"])
arr(ax,13.68,8.46,13.65,7.67,ls="--")
arr(ax,11.85,8.21,12.18,8.03)
arr(ax,11.17,6.75,11.90,7.21)
plus(ax,13.65,7.41)
arr(ax,13.33,7.41,13.46,7.41)
mat(ax,14.12,6.77,1.28,1.28,"s",label=r"$S_t^{\rm lin}$")
arr(ax,13.86,7.41,14.05,7.41)
vec(ax,16.05,8.10,1.24,.38,"q",label=r"$\phi(q_t)$")
arr(ax,15.46,7.41,16.38,7.41);arr(ax,16.66,8.00,16.70,7.65)
txt(ax,16.74,7.40,r"$\times$",13)
arr(ax,17.03,7.40,18.03,7.40)
vec(ax,18.10,7.20,1.26,.38,"q",label=r"$o_t$")
txt(ax,16.68,6.69,r"$\,/\,z_t^\top\phi(q_t)$",7.8)
txt(ax,15.05,5.48,"Fixed matrix + normalization vector",7.5,color=C["muted"])
# KDA feedback pipeline, spatially separate below.
ax.plot([.2,19.8],[4.91,4.91],color="#D8DDE1",lw=.7)
txt(ax,.25,4.53,"(c) KDA: forget, predict, correct, and read",8.7,ha="left",weight="bold")
mat(ax,.45,1.32,1.28,1.28,"s",label=r"$S_{t-1}$")
vec(ax,2.01,3.17,1.18,.28,"a",label=r"$\alpha_t$")
arr(ax,1.8,1.96,2.31,1.96)
txt(ax,2.55,1.96,r"$\odot$",12)
arr(ax,2.57,3.09,2.57,2.19)
arr(ax,2.79,1.96,3.22,1.96)
mat(ax,3.28,1.32,1.28,1.28,"s",label=r"$\bar S_t$",highlight=True)
arr(ax,4.62,1.96,5.27,1.96)
vec(ax,5.00,3.17,1.06,.28,"k",label=r"$k_t$")
arr(ax,5.53,3.10,5.53,2.22)
txt(ax,5.53,1.96,r"$\times$",12)
arr(ax,5.80,1.96,6.24,1.96)
vec(ax,6.32,1.76,1.15,.38,"v",label=r"$\hat v_t$")
vec(ax,7.93,3.17,1.15,.28,"v",label=r"$v_t$")
arr(ax,7.52,1.96,8.30,1.96)
plus(ax,8.51,1.96,s=r"$-$")
arr(ax,8.51,3.07,8.51,2.20)
arr(ax,8.72,1.96,9.20,1.96)
vec(ax,9.26,1.76,1.15,.38,"d",label=r"$\delta_t$")
txt(ax,9.83,1.02,r"$\beta_t(v_t-\hat v_t)$",7.8,color=C["d"])
arr(ax,10.47,1.96,11.13,1.96)
mat(ax,11.20,1.32,1.28,1.28,"d",label=r"$\delta_t k_t^\top$")
arr(ax,12.54,1.96,13.04,1.96);plus(ax,13.27,1.96)
# Decayed state's write dependency passes above the residual chain.
arr(ax,3.90,2.72,3.90,3.89,ls="--")
arr(ax,3.90,3.89,13.27,3.89,ls="--")
arr(ax,13.27,3.89,13.27,2.21,ls="--")
arr(ax,13.51,1.96,13.91,1.96)
mat(ax,13.98,1.32,1.28,1.28,"s",label=r"$S_t$")
arr(ax,15.32,1.96,16.11,1.96)
vec(ax,15.81,3.17,1.15,.28,"q",label=r"$q_t$")
arr(ax,16.38,3.09,16.38,2.20)
txt(ax,16.38,1.96,r"$\times$",12)
arr(ax,16.64,1.96,17.17,1.96)
vec(ax,17.25,1.76,1.15,.38,"q",label=r"$o_t$")
txt(ax,1.09,.64,"old memory",7.3,color=C["muted"])
txt(ax,3.91,.64,"channel decay",7.3,color=C["muted"])
txt(ax,6.90,.64,"prediction",7.3,color=C["muted"])
txt(ax,11.86,.64,"residual write",7.3,color=C["muted"])
txt(ax,14.61,.64,"new memory",7.3,color=C["muted"])
txt(ax,17.82,.64,"query readout",7.3,color=C["muted"])
save(fig,"kda_memory_bridge",
     "Schematic conceptual bridge: softmax KV history, factorizable linear memory, exact KDA token dependencies.")

# Figure 2: preparation/materialization versus request-head streaming.
fig,ax=canvas(6.55,3.47,20,11.0)
txt(ax,.18,10.60,"(a) GPU dataflow retained by the CPU port",8.6,ha="left",weight="bold")
txt(ax,10.33,10.60,"(b) AMX streaming redesign",8.6,ha="left",weight="bold")
ax.plot([10.0,10.0],[.35,10.8],color="#D8DDE1",lw=.7)
centers=[1.70,4.70,7.70]
txt(ax,5.0,9.94,"Parallel chunk preparation",7.7,color=C["muted"])
for i,x in enumerate(centers):
    txt(ax,x,9.36,rf"chunk {i}",7.6,weight="bold")
    mat(ax,x-.64,7.83,.72,.72,"a",rows=4,cols=4,tri=True)
    arr(ax,x+.14,8.19,x+.51,8.19)
    mat(ax,x+.55,7.83,.72,.72,"a",rows=4,cols=4,tri=True)
    txt(ax,x-.27,8.93,r"$A_c$",7.6)
    txt(ax,x+.91,8.93,r"$M_c=A_c^{-1}$",7.6)
    arr(ax,x+.91,7.74,x+.29,7.26)
    mat(ax,x-.73,6.45,.60,.50,"v",rows=3,cols=4)
    mat(ax,x+.06,6.45,.60,.50,"k",rows=3,cols=4)
    txt(ax,x-.42,7.18,r"$U_c$",7.5,color=C["v"])
    txt(ax,x+.36,7.18,r"$Z_c$",7.5,color=C["k"])
    txt(ax,x,6.17,r"$F_c,\ W_c,\ d_c$",7.0,color=C["muted"])
region(ax,.50,5.91,8.88,1.46,fc=(.94,.96,.98,.35))
txt(ax,9.62,6.65,"buffers",7.0,color=C["muted"],rotation=90)
txt(ax,5.0,5.38,"Ordered state advance",7.7,color=C["muted"])
sx=[.46,3.28,6.10,8.92]
for i,x in enumerate(sx):
    mat(ax,x,3.87,.75,.75,"s",rows=4,cols=4)
    txt(ax,x+.375,4.89,rf"$S_{i}$",7.8,color=C["s"])
    if i<3:
        arr(ax,x+.84,4.245,sx[i+1]-.05,4.245)
        txt(ax,(x+.75+sx[i+1])/2,4.58,rf"$\Delta_{i}$",7.6,color=C["d"])
        arr(ax,centers[i],5.86,(x+.75+sx[i+1])/2,4.70)
# Snapshot and delta tray.
region(ax,.50,2.18,8.88,1.28,fc=(.96,.97,.98,.40))
for i,x in enumerate(centers):
    mat(ax,x-.59,2.35,.49,.49,"s",rows=3,cols=3)
    mat(ax,x+.12,2.35,.55,.49,"d",rows=3,cols=4)
    txt(ax,x,3.13,rf"$S_{{{i}}}^{{\rm snap}},\ \Delta_{i}$",7.1)
    arr(ax,sx[i]+.375,3.78,x-.35,3.43,ls="--",width=.8)
    arr(ax,(sx[i]+.75+sx[i+1])/2,4.10,x+.41,3.42,width=.8)
txt(ax,9.62,2.85,"buffers",7.0,color=C["muted"],rotation=90)
txt(ax,5.0,1.80,"Parallel chunk readout",7.7,color=C["muted"])
for i,x in enumerate(centers):
    arr(ax,x,2.10,x,1.36)
    mat(ax,x-.44,.58,.88,.52,"q",rows=3,cols=4)
    txt(ax,x,.30,rf"$O_{i}$",7.5,color=C["q"])
# AMX: independent owners, one highlighted local stream.
for j,x in enumerate((11.1,13.6,16.1,18.6)):
    mat(ax,x,9.30,.74,.48,"s",rows=3,cols=4)
    txt(ax,x+.37,9.98,rf"$h_{j}$",7.5,color=C["s"])

region(ax,10.40,.65,8.98,7.94,fc=(.96,.98,.97,.35),edge=C["s"])
txt(ax,10.66,8.24,"One request/head owner",7.6,ha="left",color=C["s"])
arr(ax,13.97,9.21,14.6,8.66,color=C["s"])
# Incoming operands, with a single state projection for stacked K,Q.
mat(ax,10.96,6.53,1.00,.98,"k",rows=3,cols=4)
mat(ax,10.96,5.54,1.00,.98,"q",rows=3,cols=4)
txt(ax,11.45,7.83,r"$[\bar K;\bar Q]$",8.2)
mat(ax,13.10,6.18,1.16,1.16,"s",label=r"$S_{\rm in}^{\top}$")
arr(ax,12.01,6.54,12.64,6.54)
txt(ax,12.81,6.54,r"$\times$",11)
arr(ax,14.32,6.76,15.20,6.76)
mat(ax,15.28,6.53,.88,.76,"v",rows=3,cols=4)
mat(ax,15.28,5.76,.88,.76,"q",rows=3,cols=4)
txt(ax,15.72,7.62,r"$[X;Y]$",8.1)
txt(ax,11.45,5.13,"pack once\njoint product",6.8,color=C["muted"])
# Causal system, direct residual solve, no inverse matrix.
mat(ax,10.95,3.72,.90,.90,"a",rows=4,cols=4,tri=True)
txt(ax,10.62,4.16,r"$A$",7.7,color=C["a"])
mat(ax,12.58,3.91,.90,.56,"d",rows=3,cols=4,label=r"$R=\mathcal{B}(V-X)$")

arr(ax,13.56,4.18,14.42,4.18)
mat(ax,14.50,3.91,.90,.56,"d",rows=3,cols=4,label=r"$\Delta$")
txt(ax,13.31,3.45,r"solve $A\Delta=R$",7.5,color=C["muted"])
arr(ax,15.72,5.68,13.04,4.74,color=C["v"])
# Local readout then outgoing state, schematic math branches.
mat(ax,17.11,3.92,1.05,.55,"q",rows=3,cols=4,label=r"$O=Y+F\Delta$")
arr(ax,15.48,4.18,17.02,4.18,color=C["d"])
arr(ax,16.22,6.16,17.64,4.78,color=C["q"])
mat(ax,11.16,1.34,.97,.55,"k",rows=3,cols=4,label=r"$W$")
mat(ax,13.40,1.03,1.23,1.23,"s",label=r"$S_{\rm out}$")
arr(ax,12.20,1.63,13.31,1.63)
arr(ax,14.94,3.82,14.05,2.60,color=C["d"])
txt(ax,11.65,2.56,"paired gate scan",7.0,color=C["muted"])
txt(ax,13.99,.46,r"$S_{\rm in}\operatorname{diag}(d)+\Delta^\top W$",7.3)
# Recurrence from the committed state back to the next chunk.
arr(ax,14.72,1.54,18.65,1.54,color=C["s"])
arr(ax,18.65,1.54,18.65,7.92,color=C["s"])
arr(ax,18.65,7.92,14.74,7.92,color=C["s"])
arr(ax,14.74,7.92,14.74,7.02,color=C["s"])
arr(ax,14.74,7.02,14.31,7.02,color=C["s"])
txt(ax,18.90,2.03,"next chunk",7.3,rotation=90,color=C["s"])
save(fig,"kda_prefill_dataflow",
     "Logical GPU/CPU-port chunk graph including materialized snapshots versus implemented AMX whole-head local streaming. Logical phases do not imply one launch per operation.")

# Figure 3: physical producer packing, showing actual pair interleaving.
fig,ax=canvas(6.55,1.77,20,5.4)
txt(ax,.2,5.00,"(a) State / residual transpose-and-pack",8.5,ha="left",weight="bold")
txt(ax,10.3,5.00,"(b) Weighted-key scan emits BF16 pairs",8.5,ha="left",weight="bold")
ax.plot([9.95,9.95],[.25,5.2],color="#D8DDE1",lw=.7)
mat(ax,.45,1.38,1.95,2.42,"s",rows=8,cols=8)
# Highlight a contiguous small block of the source matrix.
ax.add_patch(Rectangle((.45,2.59),.975,1.21,fill=False,ec=C["ink"],lw=1.15))
txt(ax,1.43,4.25,r"$S[V,K]$ (FP32)",7.7)
arr(ax,2.48,2.59,3.12,2.59)
mat(ax,3.20,1.79,1.63,1.63,"s",rows=4,cols=4)
txt(ax,4.015,4.02,"$16\\times16$\nregister block",7.2)
txt(ax,4.015,1.19,"contiguous loads",7.2,color=C["muted"])
arr(ax,4.91,2.59,5.59,2.59)
mat(ax,5.67,1.80,1.63,1.63,"s",rows=4,cols=4)
txt(ax,6.48,4.02,"transpose\n+ BF16",7.2)
arr(ax,7.38,2.59,8.02,2.59)
mat(ax,8.10,1.80,1.35,1.63,"s",rows=4,cols=4)
txt(ax,8.77,4.02,"AMX\noperand",7.2)
txt(ax,5.95,.47,r"$\Delta[m,V]$ uses the same blocked producer",7.3,color=C["muted"])
# Paired weighted-key rows and channelwise scan.
vec(ax,10.47,3.20,1.62,.43,"k",label=r"$k_{2j+1}$")
vec(ax,10.47,1.72,1.62,.43,"k",label=r"$k_{2j}$")
txt(ax,12.61,4.42,"reverse channel decay",7.3)
arr(ax,12.71,3.55,12.71,2.0)
txt(ax,12.72,2.87,r"$\alpha$",9.0,color=C["a"])
arr(ax,12.18,3.42,13.75,3.42)
arr(ax,12.18,1.94,13.75,1.94)
vec(ax,13.82,3.20,1.62,.43,"k",label=r"$W_{2j+1}$")
vec(ax,13.82,1.72,1.62,.43,"k",label=r"$W_{2j}$")
arr(ax,15.51,3.42,16.22,2.73)
arr(ax,15.51,1.94,16.22,2.51)
for j in range(8):
    kind="k"
    ax.add_patch(Rectangle((16.36+j*.32,2.21),.32,.85,
        fc=tuple(np.array(colors.to_rgb(C[kind]))*(.82 if j%2==0 else .45)+(.18 if j%2==0 else .55)),
        ec="white",lw=.7))
txt(ax,17.64,3.79,"paired B-operand bytes",7.5)
txt(ax,17.64,1.56,r"$[W_{2j,d},\,W_{2j+1,d}]$",7.6)
txt(ax,15.8,.47,"FP32 scan → BF16 pair → tile load",7.3,color=C["muted"])
save(fig,"kda_operand_production",
     "Blocked SIMD FP32 transpose/BF16 packing and reverse weighted-key producer in the implementation; vector output still passes through cache to tile loads.")

# Figure 4: decode task ownership and live register grain.
fig,ax=canvas(6.55,1.94,20,6.1)
txt(ax,.2,5.69,"(a) Cooperative GPU tile → CPU memory tile",8.5,ha="left",weight="bold")
txt(ax,10.3,5.69,"(b) AMX CPU: one live SIMD state row",8.5,ha="left",weight="bold")
ax.plot([9.97,9.97],[.2,5.9],color="#D8DDE1",lw=.7)
mat(ax,.57,1.13,2.25,3.76,"s",rows=8,cols=8)
txt(ax,1.70,.65,"$32\\times128$ FP32\n16 KiB",7.1)
for i,label in enumerate(("decay","predict","correct","read")):
    y=4.30-i*.88
    arr(ax,2.90,y,4.36,y)
    # A full state-tile memory pass, not a GPU kernel launch.
    for b in range(8):
        ax.add_patch(Rectangle((4.47+b*.36,y-.14),.36,.28,
                              fc="#D7E7E2",ec="white",lw=.5))
    txt(ax,7.71,y,label,7.5,ha="left")
txt(ax,6.05,.65,"Four memory sweeps",7.1,color=C["muted"])
# A state row is read once and carried through the recurrence.
mat(ax,10.51,2.12,1.32,2.69,"s",rows=8,cols=6)
ax.add_patch(Rectangle((10.51,2.12+4*2.69/8),1.32,2.69/8,
                      fill=False,ec=C["ink"],lw=1.25))
txt(ax,11.17,1.73,r"$S[v,:]$",7.8)
arr(ax,11.94,3.60,12.68,3.60)
for b in range(8):
    mat(ax,12.81+b*.51,3.29,.44,.61,"s",rows=1,cols=2)
txt(ax,14.82,4.49,"8 ZMM registers = 512 B",7.8)
txt(ax,14.82,2.69,r"$s\leftarrow s\odot\alpha\;\to\;\delta\;\to\;s+\delta k^\top\;\to\;s q$",7.8)
arr(ax,14.85,3.19,14.85,2.96)
arr(ax,16.92,3.60,18.67,3.60,color=C["s"])
mat(ax,18.75,3.30,.99,.58,"s",rows=1,cols=4)
txt(ax,19.23,4.36,"store",7.3)
txt(ax,15.36,1.28,"Independent request/head states",7.3,color=C["muted"])
for i in range(8):
    mat(ax,12.2+i*.71,.53,.50,.54,"s",rows=3,cols=3)
save(fig,"kda_decode_granularity",
     "CPU port BV32 multi-sweep memory residency versus implemented whole-head row-resident AVX-512 recurrence. Original GPU decode is one fused kernel.")

# Figure 5: accepted complete-core results; the raw experiment stays frozen.
analysis_path=ROOT/"reports/kda_system/gpu_naive_port_v5_20261111/benchmark/analysis.json"
data=json.loads(analysis_path.read_text())
order=["S_B1","M_B1","L_B1","M_B4_equal","M_B4_ragged"]
cells={x["case"]:x for x in data["cells"]
       if x["cores"]==64 and x["boundary"]=="complete_prefill_KDA"}
assert all(cells[x]["accepted_relative_comparison"] for x in order)
fig,axes=plt.subplots(1,2,figsize=(6.55,2.12),
                      gridspec_kw={"width_ratios":[1.62,1.0]})
fig.subplots_adjust(left=.065,right=.986,bottom=.245,top=.74,wspace=.28)
x=np.arange(5)
for delta,variant,color,label in (
    (-.16,"amx_C64",C["s"],"AMX C64 (same chunk)"),
    (.16,"amx_C32",C["k"],"AMX C32 (separate arm)")):
    vals=[cells[k]["variants"][variant]["speedup"] for k in order]
    axes[0].bar(x+delta,vals,.29,color=color,zorder=3,label=label)
    for xx,v in zip(x+delta,vals):
        axes[0].text(xx,v+.045,f"{v:.2f}",ha="center",va="bottom",fontsize=6.0)
axes[0].axhline(1,color=C["a"],lw=.8,ls="--",zorder=2)
axes[0].set_xticks(x,["B1\n326","B1\n1,286","B1\n6,843",
                      "B4\nequal","B4\nunequal"],fontsize=7)
axes[0].set_ylabel("Speedup over CPU port",fontsize=7.5)
axes[0].set_ylim(0,3.03);axes[0].set_yticks([0,1,2,3])
axes[0].tick_params(axis="y",labelsize=7)
axes[0].legend(loc="upper left",bbox_to_anchor=(0,1.27),ncol=1,
               frameon=False,fontsize=6.6,handlelength=1.2,
               borderaxespad=0,labelspacing=.25)
axes[0].text(0,1.39,"(a) Complete prefill, 64 cores",transform=axes[0].transAxes,
             ha="left",va="center",fontsize=8,fontweight="bold")
sc=sorted((z for z in data["cells"] if z["case"]=="M_B4_ragged"),
          key=lambda z:z["cores"])
assert len(sc)==5 and all(z["accepted_relative_comparison"] for z in sc)
pc=[z["cores"] for z in sc]
axes[1].plot(pc,[z["baseline_median_ms"] for z in sc],
             "o--",color=C["a"],ms=3,lw=1.2,label="CPU port C64")
axes[1].plot(pc,[z["variants"]["amx_C64"]["median_ms"] for z in sc],
             "s-",color=C["s"],ms=3,lw=1.2,label="AMX C64")
axes[1].set_xticks(pc);axes[1].tick_params(labelsize=7)
axes[1].set_ylim(0,49);axes[1].set_yticks([0,10,20,30,40])
axes[1].set_ylabel("Latency (ms)",fontsize=7.5)
axes[1].set_xlabel("Balanced CPU workers",fontsize=7.5,labelpad=2)
axes[1].legend(loc="upper left",bbox_to_anchor=(0,1.27),
               frameon=False,fontsize=6.6,handlelength=1.6,
               borderaxespad=0,labelspacing=.25)
axes[1].text(0,1.39,"(b) Unequal B4, C64",transform=axes[1].transAxes,
             ha="left",va="center",fontsize=8,fontweight="bold")
for ax in axes:
    ax.grid(axis="y",color="#E8ECEF",lw=.6,zorder=0)
    ax.spines[["right","top"]].set_visible(False)
    ax.spines[["left","bottom"]].set_color("#B7C0C7")
    ax.tick_params(length=2)
save(fig,"kda_complete_evaluation",
     "Accepted fixed-C64 complete prefill comparison, separate C32 sensitivity, and raw B4-ragged worker scaling; no GPU hardware latency.")
receipts[-1]["analysis_sha256"]=hashlib.sha256(analysis_path.read_bytes()).hexdigest()

receipt={"complete":True,"generator":str(Path(__file__).relative_to(ROOT)),
         "figures":receipts,
         "rule":"Diagrams are schematic algorithm/architecture illustrations, not measured GPU traces."}
(PREVIEW.parent/"FIGURE_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps({"complete":True,"figures":[x["name"] for x in receipts],
                  "preview_dir":str(PREVIEW)},indent=2))
