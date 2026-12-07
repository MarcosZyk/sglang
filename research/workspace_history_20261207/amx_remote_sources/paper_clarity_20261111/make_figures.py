"""Pictorial figures for the reader-oriented KDA manuscript.
Run inside the existing Docker environment; no experiment sources are touched.
"""
import os, sys, json, hashlib
from pathlib import Path
sys.path.insert(0, "/workspace/.cache/research_py")
os.environ.setdefault("MPLCONFIGDIR", "/workspace/.cache/mpl_paper_clarity")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
from matplotlib import colors
import numpy as np

ROOT=Path("/workspace")
OUT=ROOT/"paper/generated"
PREVIEW=ROOT/"reports/paper_clarity_20261111/figures"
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


def number_matrix(ax,x,y,values,kind="s",w=1.25,h=1.25,label=None):
    rows=len(values);cols=len(values[0])
    mat(ax,x,y,w,h,kind,rows=rows,cols=cols)
    for i,row in enumerate(values):
        for j,value in enumerate(row):
            txt(ax,x+(j+.5)*w/cols,y+(rows-i-.5)*h/rows,
                str(value),9.4,weight="bold")
    if label:txt(ax,x+w/2,y+h+.32,label,7.8)
def number_vector(ax,x,y,values,kind="v",w=.64,h=1.25,label=None):
    number_matrix(ax,x,y,[[v] for v in values],kind,w,h,label)

# Figure 1: no feature-map notation; one fully numerical KDA update.
fig,ax=canvas(6.55,3.35,20,10.6)
txt(ax,.22,10.13,"(a) From separate observations to a fixed matrix",8.6,ha="left",weight="bold")
txt(ax,.53,9.41,"Self-attention: keep the history",7.8,ha="left")
mat(ax,.65,6.84,1.06,1.90,"k",rows=5,cols=3,label="keys")
mat(ax,3.98,6.84,1.06,1.90,"v",rows=5,cols=3,label="values")
vec(ax,2.16,8.53,1.16,.29,"q",label="query")
arr(ax,1.77,7.76,2.63,7.76)
arr(ax,2.74,8.46,2.88,8.14)
vec(ax,2.74,6.95,.29,1.64,"q",n=5,vertical=True)
txt(ax,3.29,7.77,"weights",6.8,rotation=90)
arr(ax,3.92,7.75,3.20,7.75)
arr(ax,3.02,6.85,3.02,6.41)
vec(ax,2.43,5.97,1.18,.29,"q",label="output")
txt(ax,5.58,7.73,"→",17,color=C["muted"])
txt(ax,6.29,9.41,"Dot-product memory: accumulate associations",7.8,ha="left")
for i,x in enumerate((6.75,8.42,10.09)):
    mat(ax,x,7.20,.92,.92,"s",rows=3,cols=3)
    txt(ax,x+.46,8.59,rf"$v_{i+1}k_{i+1}^\top$",7.7)
    if i<2:txt(ax,x+1.28,7.66,"+",11)
txt(ax,11.39,7.66,"=",12)
mat(ax,12.03,6.96,1.39,1.39,"s",label="memory S")
arr(ax,13.50,7.66,14.39,7.66)
txt(ax,14.61,7.66,"×",12)
vec(ax,14.05,8.62,1.12,.28,"q",label="query q")
arr(ax,14.61,8.56,14.61,7.91)
arr(ax,14.85,7.66,15.59,7.66)
vec(ax,15.68,7.48,1.30,.35,"q",label="output")
txt(ax,12.59,6.29,"Rows: value coordinates   Columns: key coordinates",7.2)
txt(ax,12.59,5.78,"Matrix size stays fixed as more tokens arrive",7.4,color=C["muted"])
ax.plot([.2,19.8],[5.33,5.33],color="#D8DDE1",lw=.7)

txt(ax,.22,4.89,"(b) One KDA token, worked in two coordinates",8.6,ha="left",weight="bold")
y=1.40
number_matrix(ax,.48,y,[[2,0],[0,3]],w=1.37,h=1.37,label="Old memory")
number_matrix(ax,3.25,y,[[1,0],[0,3]],w=1.37,h=1.37,label="Forgotten memory")
number_vector(ax,6.20,y,[1,0],w=.66,h=1.37,label="Prediction")
number_vector(ax,9.15,y,[1,1],"d",w=.66,h=1.37,label="Correction")
number_matrix(ax,12.54,y,[[2,0],[1,3]],w=1.37,h=1.37,label="New memory")
number_vector(ax,17.54,y,[2,1],"q",w=.66,h=1.37,label="Output")
for x1,x2 in ((1.94,3.17),(4.71,6.12),(6.95,9.07),(9.90,12.46),(14.00,17.46)):
    arr(ax,x1,y+.69,x2,y+.69)
txt(ax,2.55,.95,r"decay $(\frac{1}{2},1)$",7.5)
txt(ax,5.43,.95,r"key $(1,0)^\top$",7.5)
txt(ax,8.03,.95,r"value $(2,1)^\top$",7.5)
txt(ax,8.03,.45,r"full write: $\beta=1$",7.2)
txt(ax,11.18,.93,r"write $\delta k^\top$",7.6,color=C["d"])
txt(ax,15.68,.95,r"query $(1,0)^\top$",7.5)
# Decayed memory is retained and receives the correction write.
arr(ax,3.94,2.90,3.94,3.68,ls="--",color=C["s"])
arr(ax,3.94,3.68,13.22,3.68,ls="--",color=C["s"])
arr(ax,13.22,3.68,13.22,2.89,ls="--",color=C["s"])
txt(ax,8.6,4.13,"Retain the decayed matrix; correct its addressed column",7.1,color=C["s"])
save(fig,"kda_memory_bridge",
     "Dot-product reassociation and the exact 2x2 numerical KDA example in the manuscript; no normalized feature-map symbols.")

# Figure 2: name a table's role beside its pictorial contents.
fig,ax=canvas(6.55,3.75,20,11.8)
txt(ax,.18,11.40,"(a) GPU schedule retained by the CPU port",8.4,ha="left",weight="bold")
txt(ax,10.31,11.40,"(b) AMX: compute beside current memory",8.4,ha="left",weight="bold")
ax.plot([10,10],[.30,11.57],color="#D8DDE1",lw=.7)
centers=[1.66,4.66,7.66]
txt(ax,4.85,10.73,"Chunks prepare their responses independently",7.3)
for i,x in enumerate(centers):
    txt(ax,x,10.22,rf"chunk {i+1}",7.4,weight="bold")
    mat(ax,x-.70,8.78,.67,.67,"a",rows=4,cols=4,tri=True)
    mat(ax,x+.42,8.78,.67,.67,"a",rows=4,cols=4,tri=True)
    txt(ax,x-.36,9.75,r"$A$",7.4)
    txt(ax,x+.75,9.75,r"inverse $M$",7.4)
    arr(ax,x+.02,9.11,x+.36,9.11)
    arr(ax,x+.76,8.70,x-.47,8.09)
    mat(ax,x-.79,7.50,.58,.50,"v",rows=3,cols=4)
    mat(ax,x-.79,6.76,.58,.50,"k",rows=3,cols=4)
    txt(ax,x-.06,7.75,"zero-memory\nwrites U",6.5,ha="left")
    txt(ax,x-.06,7.01,"memory\nresponse Z",6.5,ha="left")
region(ax,.38,6.32,9.10,2.17,fc=(.94,.96,.98,.35))
txt(ax,4.88,6.47,"Also retain output weights F and end keys W",6.7,color=C["muted"])
txt(ax,4.92,5.87,"Advance memory in token order",7.6)
states=[.48,3.29,6.10,8.91]
for i,x in enumerate(states):
    mat(ax,x,4.47,.72,.72,"s",rows=4,cols=4)
    txt(ax,x+.36,5.46,rf"$S_{i}$",7.5,color=C["s"])
    if i<3:
        mid=(x+.72+states[i+1])/2
        arr(ax,x+.79,4.83,states[i+1]-.05,4.83)
        txt(ax,mid,5.18,r"corrections $\Delta$",6.4,color=C["d"])
        arr(ax,centers[i],6.26,mid,5.32)
region(ax,.39,2.46,9.10,1.47,fc=(.96,.97,.98,.40))
for i,x in enumerate(centers):
    mat(ax,x-.61,2.64,.52,.52,"s",rows=3,cols=3)
    mat(ax,x+.10,2.64,.56,.52,"d",rows=3,cols=4)
    # One tray label describes all saved interfaces.
    arr(ax,states[i]+.36,4.38,x-.35,3.92,ls="--")
    arr(ax,(states[i]+.72+states[i+1])/2,4.71,x+.38,3.92)
txt(ax,4.94,3.60,"Saved incoming memories and corrections",7.0)
txt(ax,4.94,2.08,"Read outputs in parallel",7.6)
for i,x in enumerate(centers):
    arr(ax,x,2.39,x,1.41)
    mat(ax,x-.47,.78,.94,.50,"q",rows=3,cols=4)
    txt(ax,x,.48,rf"output $O_{i+1}$",7)
# AMX owner set: one entire memory per request/head, one stream highlighted.
for j,x in enumerate((11.0,13.55,16.10,18.63)):
    mat(ax,x,10.17,.74,.45,"s",rows=3,cols=4)
    txt(ax,x+.37,10.89,rf"head {j+1}",6.8)
arr(ax,13.92,10.09,14.61,9.42,color=C["s"])
region(ax,10.36,.78,9.06,8.65,fc=(.96,.98,.97,.35),edge=C["s"])
txt(ax,10.61,9.04,"One worker / one request-head memory",7.3,ha="left",color=C["s"])
mat(ax,10.91,7.08,.98,.76,"k",rows=3,cols=4)
mat(ax,10.91,6.31,.98,.76,"q",rows=3,cols=4)
txt(ax,11.40,8.31,"weighted\nkeys + queries",7.1)
mat(ax,13.08,6.58,1.13,1.13,"s",label="memory")
arr(ax,11.98,7.08,12.58,7.08)
txt(ax,12.77,7.08,"×",11)
arr(ax,14.29,7.13,15.24,7.13)
mat(ax,15.32,7.09,.86,.64,"v",rows=3,cols=4)
mat(ax,15.32,6.44,.86,.64,"q",rows=3,cols=4)
txt(ax,16.46,7.42,"old predictions X",6.5,ha="left",color=C["v"])
txt(ax,16.46,6.78,"old outputs Y",6.5,ha="left",color=C["q"])

mat(ax,10.93,4.37,.90,.90,"a",rows=4,cols=4,tri=True)
txt(ax,11.38,5.69,"feedback\nA",7)
mat(ax,12.65,4.54,.86,.56,"d",rows=3,cols=4)
txt(ax,13.08,5.60,"proposed\nwrites R",6.9)
mat(ax,15.03,4.54,.86,.56,"d",rows=3,cols=4)
txt(ax,15.46,5.60,"actual\ncorrections Δ",6.9)
# A supplies the solve, not the proposed-write calculation R.
arr(ax,11.38,4.29,11.38,4.15,style="-")
arr(ax,11.38,4.15,14.27,4.15,style="-")
arr(ax,14.27,4.15,14.27,4.58)
plus(ax,14.27,4.82,s="")
arr(ax,13.60,4.82,14.07,4.82)
arr(ax,14.47,4.82,14.94,4.82)
txt(ax,12.28,3.87,"direct forward solve",6.9)
arr(ax,15.73,6.31,13.11,5.86,color=C["v"])
mat(ax,17.31,4.54,.93,.56,"q",rows=3,cols=4,label="output O")
arr(ax,15.97,4.82,17.22,4.82,color=C["d"])
arr(ax,17.34,6.36,17.78,5.60,color=C["q"])
mat(ax,11.23,1.74,.90,.57,"k",rows=3,cols=4,label="end keys W")
mat(ax,13.44,1.42,1.18,1.18,"s",label="updated memory")
arr(ax,12.22,2.02,13.35,2.02)
arr(ax,15.42,4.45,14.03,3.18,color=C["d"])
txt(ax,11.68,1.29,"end decay",6.8)
txt(ax,14.02,.61,"Carry memory; reuse scratch",7.1,color=C["s"])
arr(ax,14.70,2.02,18.64,2.02,color=C["s"])
arr(ax,18.64,2.02,18.64,8.57,color=C["s"])
arr(ax,18.64,8.57,14.69,8.57,color=C["s"])
arr(ax,14.69,8.57,14.69,7.28,color=C["s"])
arr(ax,14.69,7.28,14.29,7.28,color=C["s"])
txt(ax,18.97,2.92,"next chunk",7.2,rotation=90,color=C["s"])
save(fig,"kda_prefill_dataflow",
     "Same chunk equations with parallel GPU preparation/transforms/snapshots versus AMX actual-correction solve and immediate state reuse; labels define tensor roles.")

# Figure 3: visible address ordering, not a named opaque packing helper.
fig,ax=canvas(6.55,2.03,20,6.1)
txt(ax,.2,5.72,"(a) Transpose contiguous blocks, convert once",8.3,ha="left",weight="bold")
txt(ax,10.3,5.72,"(b) Produce end keys directly in paired order",8.3,ha="left",weight="bold")
ax.plot([9.95,9.95],[.2,5.95],color="#D8DDE1",lw=.7)
mat(ax,.46,1.75,1.90,2.43,"s",rows=8,cols=8)
ax.add_patch(Rectangle((.46,2.97),.95,1.215,fill=False,ec=C["ink"],lw=1.2))
txt(ax,1.41,4.60,"memory S\nFP32",7.3)
txt(ax,1.41,1.17,"Rows: values\nColumns: keys",6.6)
arr(ax,2.45,2.96,3.12,2.96)
number_matrix(ax,3.21,2.15,[[1,2],[3,4]],w=1.62,h=1.62)
txt(ax,4.02,4.60,"16×16\nvector block",7)
arr(ax,4.92,2.96,5.60,2.96)
number_matrix(ax,5.69,2.15,[[1,3],[2,4]],w=1.62,h=1.62)
txt(ax,6.50,4.60,"transpose\nconvert to BF16",7)
arr(ax,7.39,2.96,8.02,2.96)
number_matrix(ax,8.11,2.15,[[1,3],[2,4]],w=1.36,h=1.62)
txt(ax,8.79,4.53,"tile-load\noperand",7)
txt(ax,6.02,.53,r"Corrections $\Delta^\top$ use the same block producer",7.0,color=C["muted"])
# Two weighted rows, coordinate subscripts mark exact data order.
txt(ax,12.13,4.83,"End-weighted rows\nfrom reverse scan",7.0)
for row,y in ((1,3.56),(2,2.04)):
    mat(ax,10.65,y,3.0,.49,"k",rows=1,cols=3)
    for d in range(1,4):
        txt(ax,10.65+(d-.5),y+.245,rf"$W_{{{row},{d}}}$",7.2)
    txt(ax,12.15,y+.72,rf"token {row}",6.9)
arr(ax,13.76,3.80,14.71,3.12)
arr(ax,13.76,2.28,14.71,2.91)
# Pairs use alternating shading to make adjacent token order visible.
for ix,(row,d) in enumerate(((1,1),(2,1),(1,2),(2,2),(1,3),(2,3))):
    x=14.82+ix*.75
    base=np.array(colors.to_rgb(C["k"]))
    fc=tuple(base+(1-base)*(.36 if row==1 else .70))
    ax.add_patch(Rectangle((x,2.52),.75,.89,fc=fc,ec="white",lw=.7))
    txt(ax,x+.375,2.965,rf"$W_{{{row},{d}}}$",6.4)
txt(ax,17.08,4.05,"Paired BF16 layout",7.0)
for x in (14.82,16.32,17.82):
    region(ax,x,2.52,1.5,.89,dashed=False,edge=C["k"])
txt(ax,15.02,1.61,r"column 1",6.5,ha="left")
txt(ax,16.54,1.61,r"column 2",6.5,ha="left")
txt(ax,18.03,1.61,r"column 3",6.5,ha="left")
txt(ax,15.07,.54,"No full FP32 weighted-key temporary",7.0,color=C["muted"])
save(fig,"kda_operand_production",
     "Contiguous block transpose/conversion and explicit W11,W21,W12,W22 pairing for BF16 B-operand production; equations and decay scan defined in prose.")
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
txt(ax,11.17,1.73,"one value row",7.3)
arr(ax,11.94,3.60,12.68,3.60)
for b in range(8):
    mat(ax,12.81+b*.51,3.29,.44,.61,"s",rows=1,cols=2)
txt(ax,14.82,4.49,"8 ZMM registers = 512 B",7.8)
txt(ax,14.82,2.69,"forget → predict → correct → read",7.8)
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
