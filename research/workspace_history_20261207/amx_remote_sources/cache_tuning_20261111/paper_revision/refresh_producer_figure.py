"""Pictorial figures for the reader-oriented KDA manuscript.
Run inside the existing Docker environment; no experiment sources are touched.
"""
import os, sys, json, hashlib
from pathlib import Path
sys.path.insert(0, "/workspace/.cache/research_py")
os.environ.setdefault("MPLCONFIGDIR", "/workspace/.cache/mpl_cache_tuning")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
from matplotlib import colors
import numpy as np

ROOT=Path("/workspace")
OUT=ROOT/"paper/generated"
PREVIEW=ROOT/"reports/kda_system/cache_tuning_20261111/paper_revision/figures"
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
txt(ax,15.07,.54,"BF16 pairs emitted directly",7.0,color=C["muted"])
save(fig,"kda_operand_production",
     "Contiguous block transpose/conversion and explicit W11,W21,W12,W22 pairing for BF16 B-operand production; equations and decay scan defined in prose.")

assert Path("/.dockerenv").exists()
p=ROOT/"reports/kda_system/cache_tuning_20261111/paper_revision/PRODUCER_FIGURE.json"
p.write_text(json.dumps({"complete":True,"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"figures":receipts},indent=2)+"\n")
print("PRODUCER FIGURE REFRESHED",len(receipts),flush=True)
