"""Matrix/block design illustration, following the visual method of FSA Fig. 1.

Original vector artwork. Tensor shapes, selected blocks, arithmetic and physical
BF16 pairs replace prose-filled process boxes. GPU operands are a logical
outgoing-product view, not a reproduction of compiler fragment layouts or timing.
All execution stays inside Docker; no new performance observations are generated.
"""
from pathlib import Path
import hashlib
import json
import sys

assert Path('/.dockerenv').exists(), 'Run inside Docker'
root = Path('/workspace')
sys.path.insert(0, str(root / '.cache/research_py'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5,
                     'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'svg.fonttype': 'none', 'mathtext.fontset': 'dejavusans'})
fig, ax = plt.subplots(figsize=(7.05, 3.16))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax.set(xlim=(0, 100), ylim=(0, 48))
ax.axis('off')
ink, line = '#27313a', '#8c979f'
blue, b0, b1 = '#2c6995', '#7fb7de', '#c7e1f2'
green, gf = '#32775c', '#a7d8bb'
purple, pf = '#6b5791', '#c8b7e0'
orange, of = '#a66120', '#f8dfb8'
neutral = '#f2f4f5'
texts = []

def text(x, y, s, size=7.2, color=ink, weight='normal', ha='center', va='center', rotation=0):
    texts.append(s)
    ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=color,
            fontweight=weight, rotation=rotation, zorder=7)

def rect(x, y, w, h, edge=line, fill='none', lw=.6, style='-', z=1):
    ax.add_patch(Rectangle((x,y),w,h,edgecolor=edge,facecolor=fill,
                          linewidth=lw,linestyle=style,zorder=z))

def arrow(points, color=ink, lw=.8, style='-', head=True):
    for s,e in zip(points[:-2],points[1:-1]):
        ax.plot([s[0],e[0]],[s[1],e[1]],color=color,linewidth=lw,linestyle=style)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],
        arrowstyle='-|>' if head else '-', mutation_scale=7.5,
        linewidth=lw,color=color,linestyle=style))

def number(x,y,n):
    ax.add_patch(Circle((x,y),1.05,facecolor='white',edgecolor=orange,linewidth=.8,zorder=6))
    text(x,y,str(n),7,orange,'bold')

def matrix(x,y,w,h,rows,cols,colors=None,edge=line,lw=.6):
    # Index row zero is at the top, matching tensor diagrams and the pair inset.
    for r in range(rows):
        for c in range(cols):
            fill=neutral if colors is None else colors(r,c)
            rect(x+c*w/cols,y+(rows-r-1)*h/rows,w/cols,h/rows,
                 edge=line,fill=fill,lw=.32)
    rect(x,y,w,h,edge=edge,lw=lw)

def dims(x,y,w,h,hlabel,vlabel):
    text(x+w/2,y+h+.95,hlabel,6.8)
    text(x-1.35,y+h/2,vlabel,6.8,rotation=90)

def chunk_source(x,y,label,cols=4,kind='keys',tile=False):
    w,h=12,7.0
    if kind=='keys':
        # Stacked sheets signify independent key and gate tensors.
        rect(x+.8,y+.7,w,h,edge=line,fill='#fafbfc',lw=.5)
    def colors(r,c):
        if 2<=r<6:
            if kind=='keys':return b0 if r%2==0 else b1
            if not tile or c in (1,2):return gf
        return neutral
    matrix(x,y,w,h,8,cols,colors,edge=blue if kind=='keys' else green)
    text(x+w/2,y+h+1.55,label,7.4)
    # A visible rectangle selects four token rows; GPU delta selects value columns.
    x0=x+3 if tile else x
    ww=6 if tile else w
    rect(x0,y+1.75,ww,3.5,edge=green if kind=='delta' else blue,lw=1.1)
    return w,h

# Matched source panels: orientation changes, same chunk and state semantics.
text(24.0,47.0,'(a) GPU: value-row tiles',8.4,weight='bold')
text(75.5,47.0,'(b) AMX: model-selected value rows',8.4,weight='bold')
ax.plot([49.7,49.7],[12.1,47.2],color='#d2d7db',linewidth=.7)

chunk_source(4.0,36.3,r'$k,\alpha\ [T,D_k]$',kind='keys')
chunk_source(31.0,36.3,r'$\Delta\ [T,D_v]$',kind='delta',tile=True)
chunk_source(55.0,36.3,r'$\Delta\ [T,D_v]$',kind='delta',tile=True)
chunk_source(82.0,36.3,r'$k,\alpha\ [T,D_k]$',kind='keys')
# Token rows run downward; the producer traverses the highlighted chunk upward.
arrow([(96.5,38.1),(96.5,41.5)],blue)
text(96.5,42.35,'0',6.4,blue)
text(96.5,37.25,r'$m-1$',6.4,blue)

# Boundaries locate the tensor representations rather than narrating a process.
rect(1.3,12.8,46.3,19.9,edge=line,style=(0,(3,2)),lw=.65)
text(24.4,33.0,'SM / dot fragments',7.0,color=line)
rect(52.0,12.8,46.3,19.9,edge=line,style=(0,(3,2)),lw=.65)
text(75.1,33.0,'CPU cache / AMX',7.0,color=line)

# GPU logical product: K x m times m x Bv; transpose the result fragment.
arrow([(10,36.2),(10,29.6)],blue)
text(12.1,31.2,'gate',6.8,blue,ha='left')
arrow([(37,36.2),(37,29.6)],green)
text(39,31.2,'slice',6.8,green,ha='left')
matrix(4.0,24.2,12,4.4,4,4,lambda r,c:b0 if c%2==0 else b1,blue)
dims(4.0,24.2,12,4.4,r'$m$',r'$D_k$')
text(10,23.1,r'$W^\top$',8,blue)
matrix(31.0,24.2,8,4.4,4,2,lambda r,c:gf,green)
dims(31.0,24.2,8,4.4,r'$B_v$',r'$m$')
text(35,23.1,r'$\Delta_{\mathrm{tile}}$',8,green)
text(23.1,26.3,r'$\times$',12)
# Orange arithmetic glyph, not another text box.
arrow([(10,24.1),(10,21.8),(21.6,21.8)],blue)
arrow([(35,24.1),(35,21.8),(25.8,21.8)],green)
rect(21.5,20.25,4.5,3.1,edge=orange,fill=of,lw=.75)
text(23.75,21.8,'dot',6.5,orange,'bold')
arrow([(23.7,20.2),(23.7,18.5),(14,18.5)],orange)
matrix(6.0,14.2,8,4.2,4,2,lambda r,c:of,orange)
dims(6.0,14.2,8,4.2,r'$B_v$',r'$D_k$')
text(10,13.2,r'$U$',7.5,orange)
# Fragment transpose maps K-by-Bv update into canonical Bv-by-K rows.
arrow([(14.1,16.3),(29.6,16.3)],purple)
text(22.0,17.5,r'$\mathsf{T},\ +$',8,purple)
matrix(30.0,14.2,13,4.2,4,4,
       lambda r,c:pf if r in (1,2) else neutral,purple)
rect(30.0,15.25,13,2.1,edge=purple,lw=1.1)
text(36.5,13.2,r'$S[D_v,D_k]$',7.4,purple)
text(36.5,19.7,'one value tile',6.6,purple)
text(24.2,11.6,r'Grid: $(\mathrm{sequence},\mathrm{head},\mathrm{value\ tile})$',7.0)

# AMX: the CPU writes operands in the consumer's orientation and storage format.
arrow([(61,36.2),(61,29.6)],green)
text(63.2,31.2,'transpose',6.8,green,ha='left')
arrow([(88,36.2),(88,29.6)],blue)
text(90.0,31.2,'scan',6.8,blue,ha='left')
number(85.5,31.4,1)
matrix(55.0,24.2,12,4.4,4,4,lambda r,c:gf,green)
dims(55.0,24.2,12,4.4,r'$m$',r'$v$')
text(61,23.1,r'$A=\mathrm{bf16}(\Delta^\top)$',7.1,green)
# Each outer rectangle is one adjacent-row BF16 pair; narrow colored halves
# expose the physical packed format rather than drawing an ordinary W matrix.
matrix(81.0,24.2,14,4.4,2,8,lambda r,c:b0 if c%2==0 else b1,blue)
for pair in range(4):
    rect(81.0+pair*3.5,24.2,3.5,4.4,edge=blue,lw=.7)
dims(81.0,24.2,14,4.4,r'$D_k\ \mathrm{pairs}$',r'$m/2$')
text(88,23.1,r'$B=\mathrm{pack}(W)$',7.4,blue)
number(96.7,26.3,2)
text(74.2,26.3,r'$\times$',12)
arrow([(61,24.1),(61,21.8),(71.4,21.8)],green)
arrow([(88,24.1),(88,21.8),(76.4,21.8)],blue)
rect(71.3,20.25,5.3,3.1,edge=orange,fill=of,lw=.75)
text(73.95,21.8,'TMUL +',6.1,orange,'bold')
arrow([(73.95,20.2),(73.95,18.5)],orange)
matrix(67.0,14.2,14,4.2,4,4,lambda r,c:pf if r in (1,2) else neutral,purple)
rect(67.0,15.25,14,2.1,edge=purple,lw=1.1)
text(74.0,13.2,r'$S[D_v,D_k]$ (FP32)',7.3,purple)
number(64.5,16.3,3)
# Same memory state is updated and then used by the next chunk.
arrow([(81.1,16.3),(92.6,16.3),(92.6,19.5),(77.0,19.5)],purple)
text(93.9,17.9,r'$\times d$',6.8,purple,ha='left')
text(74.7,11.6,r'Tasks: $(\mathrm{sequence},\mathrm{head},\mathrm{value\ tile})$',6.7)

# Physical layout zoom: two temporal rows become adjacent BF16 halves per key.
ax.plot([1.3,98.3],[10.2,10.2],color='#d2d7db',linewidth=.65)
number(3.0,8.2,2)
text(5.0,8.2,'One row pair',7.0,weight='bold',ha='left')
text(30.3,8.2,'FP32 weighted rows',7.0)
text(74.8,8.2,'BF16 pairs in B',7.0)
rowx,roww=18.0,23.8
for row in range(2):
    for col in range(4):
        x=rowx+col*roww/4
        y=5.05-row*2.05
        rect(x,y,roww/4,1.95,edge=blue,fill=b0 if row==0 else b1,lw=.55)
        text(x+roww/8,y+.97,rf'$w_{{{row},{col}}}$',6.8)
    text(rowx-1.4,6.02-row*2.05,str(row),6.7,blue)
# Conversion label is short and the pair cells carry the explanation.
arrow([(43.0,5.0),(54.8,5.0)],orange)
text(48.9,6.25,'bf16',6.6,orange)
for col in range(4):
    pairx=56+col*10.0
    for row in range(2):
        x=pairx+row*4.5
        rect(x,4.0,4.5,2.0,edge=blue,fill=b0 if row==0 else b1,lw=.45)
        text(x+2.25,5.0,rf'$w_{{{row},{col}}}$',6.6)
    rect(pairx,4.0,9,2.0,edge=blue,lw=.75)
    text(pairx+4.5,2.5,rf'$k_{col}$',6.8)
text(30.0,1.15,'both rows stay in SIMD registers',6.5,color=line)
text(75.0,1.15,'two 16-bit values per key channel',6.5,color=line)

out=root/'paper/generated'
review=root/'reports/kda_system/design_comparison'
out.mkdir(exist_ok=True,parents=True)
review.mkdir(exist_ok=True,parents=True)
for suffix in ('pdf','svg'):
    fig.savefig(out/f'kernel_design_comparison.{suffix}',bbox_inches=None)
fig.savefig(review/'kernel_design_comparison.png',dpi=260,bbox_inches=None)
plt.close(fig)
source=root/'reports/kda_amx/2026-11-03/sources/sglang_operational__kernels__ops__attention__fla__chunk_delta_h.py.txt'
amxsource=root/'research/kda_system/kda_optimality_impl.inc'
fsa=review/'iclr2026.pdf'
manifest={
 'complete':True,'new_benchmarks':False,
 'visual_method':'Original matrix/block artwork: selected token/value regions, matrix orientations, dot/transposed update, physical BF16 pair zoom and numbered design steps; inspired by the data-movement method of FSA Fig.1, not copied artwork.',
 'reference_style':{'paper':'FSA, ICLR 2026','figure':1,'page':5,'sha256':hashlib.sha256(fsa.read_bytes()).hexdigest()},
 'boundary':'Outgoing update given solved deltas. Logical GPU gated operands shown; GPU gate factorization/compiler fragment layout, coefficient solve and snapshots are omitted.',
 'gpu':'Logical W^T times Delta_tile produces U[K,Bv]; fragment transpose updates canonical value-row state tiles. Source-informed structural mapping, untimed.',
 'amx':'Implemented pairwise reverse channel scan, blocked transpose to BF16 A[v,m], pair-interleaved BF16 B, BRGEMM into disjoint canonical FP32 state rows. Value-row tile and chunk are selected by a frozen CPU cost model. Each tile repeats W production; no cross-worker sharing is assumed.',
 'comparison_scope':'No claim that GPU performs full FP32 state transpose or weighted-key materialization. The new outgoing workspace is specific to the boundary and pads tails; complete-core common scratch remains. Row-pair weights are held in SIMD registers; channel tail products remain in memory.',
 'packing_contract':'B[p,k,0]=bf16(W[2p,k]); B[p,k,1]=bf16(W[2p+1,k]). Flattened storage offset is 2p*Dk+2k+lane. Odd tail pair uses zero for the absent row.',
 'toy_layout':{'key_channels':4,'shown_chunk_rows':4,'source_rows':8,'GPU_value_tile_rows':2,'schematic_dimensions_not_to_scale':True},
 'gpu_source':str(source.relative_to(root)),
 'gpu_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'gpu_line_anchors':[[86,108],[146,186],[304,316]],
 'amx_source':str(amxsource.relative_to(root)),
 'amx_source_sha256':hashlib.sha256(amxsource.read_bytes()).hexdigest(),
 'amx_function_anchors':['blocked_delta','paired_weight','tuned_update'],
 'cpu_selection':'Enumerate C16/32/64/128 and value rows16/32/64/128 under the calibrated producer/state/task model. Full-head ownership is one feasible choice.',
 'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'label_count':len(texts),
 'outputs':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [out/'kernel_design_comparison.pdf',out/'kernel_design_comparison.svg',review/'kernel_design_comparison.png']}
}
(review/'kernel_design_figure.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('MATRIX DESIGN FIGURE GENERATED: selected blocks, orientations, BF16 pairs; no timings')
