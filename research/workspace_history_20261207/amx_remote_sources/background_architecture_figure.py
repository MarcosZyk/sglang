"""Original GPU / CPU architecture schematic for the paper background.

Vector artwork: replicated SMs/cores, control, SIMD lanes, matrix tiles, cache
hierarchy and an example CPU packing path. SIMD/AMX are nested inside one CPU
core. Hardware paths are schematic; no measured throughput or area inference.
"""
from pathlib import Path
import hashlib
import json
import sys

assert Path('/.dockerenv').exists(), 'Run inside Docker'
root=Path('/workspace')
sys.path.insert(0,str(root/'.cache/research_py'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.5,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                     'mathtext.fontset':'dejavusans'})
fig,ax=plt.subplots(figsize=(7.05,2.58))
fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
ax.set(xlim=(0,100),ylim=(0,37.0))
ax.axis('off')
ink,gray='#29333b','#8a969f'
blue,bf='#2c6995','#c7e1f2'
green,gf='#32775c','#b5dabe'
orange,of='#a66120','#f8dfb8'
purple,pf='#6b5791','#d3c3e5'

def text(x,y,s,size=7.2,color=ink,weight='normal',ha='center',va='center',rotation=0):
    ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va=va,
            rotation=rotation,zorder=7)

def box(x,y,w,h,fill='none',edge=gray,lw=.7,style='-'):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge,
                          linewidth=lw,linestyle=style,zorder=1))

def arrow(points,color=ink,lw=.75,both=False,style='-'):
    for s,e in zip(points[:-2],points[1:-1]):
        ax.plot([s[0],e[0]],[s[1],e[1]],color=color,linewidth=lw,linestyle=style)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],
        arrowstyle='<->' if both else '-|>',mutation_scale=4 if both else 7,
        color=color,linewidth=lw,linestyle=style,shrinkA=0,shrinkB=0))

def lanes(x,y,w,h,n=8,fill=bf,edge=blue):
    for j in range(n):box(x+j*w/n,y,w/n,h,fill,edge,.4)

def tile(x,y,w,h,nr=3,nc=3,fill=of,edge=orange):
    for r in range(nr):
        for c in range(nc):box(x+c*w/nc,y+r*h/nr,w/nc,h/nr,fill,edge,.32)
    box(x,y,w,h,'none',edge,.65)

text(23.0,35.5,'GPU',9,weight='bold')
text(74.0,35.5,'CPU with SIMD + AMX',9,weight='bold')
# Replication is represented by small units rather than sentences about parallelism.
for j in range(5):
    x=3+j*7.2
    box(x,31.5,6.2,2.5,bf if j==0 else '#f4f6f7',blue if j==0 else gray)
    text(x+3.1,32.75,'SM',6.6)
text(41.5,32.8,r'$\cdots$',10)
for j in range(5):
    x=51.0+j*8.8
    box(x,31.5,7.8,2.5,gf if j==0 else '#f4f6f7',green if j==0 else gray)
    text(x+3.9,32.75,'Core',6.6)
text(97.0,32.8,r'$\cdots$',10)
# Dashed zoom lines distinguish device-wide units from the expanded examples.
arrow([(6.1,31.4),(6.1,29.1)],blue,style=(0,(2,2)))
arrow([(54.9,31.4),(54.9,29.1)],green,style=(0,(2,2)))
box(1.5,9.0,43.0,20.0,'#fbfcfd',blue,.85)
box(49.5,9.0,49.0,20.0,'#fbfcfd',green,.85)
text(3.0,28.0,'One SM',7.0,blue,'bold',ha='left')
text(51.0,28.0,'One CPU core',7.0,green,'bold',ha='left')

# GPU: one warp schedule controls SIMT and tensor instructions.
box(4,24.6,37.5,2.3,'#eef0f2')
text(22.75,25.75,'Warp scheduling',7.2)
lanes(5.0,20.0,35.5,2.3,16,bf,blue)
text(22.75,23.3,'Thread registers',6.8,blue)
arrow([(40.0,24.5),(40.0,22.35)])
# SIMT lanes and matrix tile glyphs, with separate data/control paths.
text(12.0,18.6,'SIMT lanes',7.0,blue,'bold')
lanes(5.0,15.35,14.0,2.0,8,bf,blue)
text(12.0,14.4,'warp of 32 threads',6.6)
text(32.0,18.6,'Tensor Cores',7.0,orange,'bold')
tile(25.0,15.0,3.5,2.4,fill=of)
text(29.5,16.2,r'$\times$',8)
tile(30.5,15.0,3.5,2.4,fill=of)
text(35.0,16.2,r'$+$',8)
tile(36.0,15.0,3.5,2.4,fill=pf,edge=purple)
arrow([(12,20.0),(12,19.4)],blue)
arrow([(32,20.0),(32,19.4)],orange)
# Local storage is inside the SM; data may stage differently across generations.
box(4,9.8,37.5,2.1,'#eff2f4')
text(22.75,10.85,'L1 / shared memory',7.0)
arrow([(6.0,12.0),(6.0,14.95)],gray,both=True)
arrow([(39.0,12.0),(39.0,14.8)],gray,both=True)

# CPU: all instruction families share core control and caches.
box(52.0,24.6,44.0,2.3,'#eef0f2')
text(74,25.75,'Instruction scheduling',7.2)
text(55.8,23.3,'Scalar',6.8,green,'bold')
text(68.7,23.3,'SIMD',7.0,blue,'bold')
text(87.2,23.3,'AMX',7.0,orange,'bold')
ax.plot([60.0,60.0],[13.0,24.0],color='#d9dee2',linewidth=.55)
ax.plot([77.5,77.5],[13.0,24.0],color='#d9dee2',linewidth=.55)
# Scalar control/ALU is a lane, SIMD is a vector, AMX is a tile register bank.
box(53.0,20.3,5.6,1.7,gf,green)
text(55.8,21.15,'reg',6.1,green)
box(53.0,15.8,5.6,2.5,gf,green)
text(55.8,17.05,'ALU',6.3,green,'bold')
arrow([(55.8,24.5),(55.8,23.9)],green)
arrow([(55.8,20.2),(55.8,18.4)],green)
lanes(62.0,20.2,13.5,1.8,8,bf,blue)
text(68.75,19.2,'ZMM: 512-bit',6.5,blue)
lanes(62.0,15.8,13.5,1.8,8,bf,blue)
text(68.75,14.7,'vector arithmetic',6.4,blue)
arrow([(68.75,24.5),(68.75,23.9)],blue)
arrow([(68.75,18.5),(68.75,17.7)],blue)
# Eight tiles of palette 1, dimension/area shown schematically.
for r in range(2):
    for c in range(4):
        tile(80.0+c*3.5,19.5+r*1.6,2.8,1.35,2,2,of,orange)
text(87.0,18.6,'8 tiles / 8 KiB',6.7,orange)
text(87.0,17.6,'16 rows × 64 B max / tile',5.9,orange)
arrow([(87.0,24.5),(87.0,23.9)],orange)
# Tile product accumulates into a FP32 tile; the glyph differs from SIMD lanes.
tile(80.0,13.7,3.3,2.0,2,3,of,orange)
text(84.2,14.7,r'$\times$',7.5)
tile(85.2,13.7,3.3,2.0,2,3,of,orange)
text(89.4,14.7,r'$+$',7.5)
tile(90.4,13.7,3.3,2.0,2,3,pf,purple)
text(87.0,12.7,'TMUL → FP32 tile',6.5,orange)
# The highlighted example is our current software boundary, not a hardware ban.
box(52.0,9.8,44.0,2.1,'#eff2f4')
text(57.0,10.85,'L1D',7.0)
lanes(65.0,10.25,10.0,1.1,8,bf,blue)
text(80.3,10.85,'packed BF16',6.5,blue)
arrow([(68.75,14.05),(68.75,11.95)],blue)
text(63.8,13.0,'store',6.2,blue)
# TILELOADD from the cache operand into the tile bank, via the outside AMX edge.
arrow([(89.0,11.95),(96.4,11.95),(96.4,20.8),(94.0,20.8)],orange)
text(95.9,16.7,'tile load',6.1,orange,rotation=90)
arrow([(92.0,13.6),(92.0,12.0)],purple)

# Device-wide memory levels: equal drawing sizes imply no capacity/bandwidth ratio.
box(4.0,5.1,37.5,2.2,'#edf0f3')
text(22.75,6.2,'Shared L2',7.0)
arrow([(22.75,9.0),(22.75,7.4)],gray,both=True)
box(4.0,1.0,37.5,2.2,'#e5eaee')
text(22.75,2.1,'HBM / device memory',7.1)
arrow([(22.75,5.0),(22.75,3.35)],gray,both=True)
box(52.0,6.35,44.0,1.3,'#edf0f3')
text(74,7.0,'Private L2',6.6)
box(52.0,3.9,44.0,1.3,'#edf0f3')
text(74,4.55,'Shared LLC',6.6)
box(52.0,1.0,44.0,1.6,'#e5eaee')
text(74,1.8,'DDR5 / host memory',7.0)
arrow([(74,9.0),(74,7.75)],gray,both=True)
arrow([(74,6.25),(74,5.35)],gray,both=True)
arrow([(74,3.8),(74,2.75)],gray,both=True)

out=root/'paper/generated'
r=root/'reports/kda_system/background_architecture'
r.mkdir(parents=True,exist_ok=True)
for suffix in ('pdf','svg'):
    fig.savefig(out/f'background_architecture.{suffix}',bbox_inches=None)
fig.savefig(r/'background_architecture.png',dpi=260,bbox_inches=None)
plt.close(fig)
intel=root/'reports/kda_system/architecture_review/intel_isa_extensions.txt'
source_receipt=r/'sources.json'
manifest={
 'complete':True,'new_benchmarks':False,
 'scope':'Schematic GPU SM and CPU core. Scalar/SIMD/AMX are CPU instruction/execution facilities. Normalized cell sizes; no capacity, area, frequency, bandwidth or FLOPs equivalence inference.',
 'hardware_facts':{'AVX512_vector_bits':512,'AMX_palette1_registers':8,'AMX_palette1_bytes':8192,'AMX_max_rows_per_tile':16,'AMX_max_bytes_per_row':64},
 'example_path':'The blue store/packed-operand and orange tile-load path depicts the current CPU producer/BRGEMM interface. It does not imply a hardware prohibition on AVX/AMX overlap. GPU local/register staging varies by generation and instruction.',
 'intel_source':str(intel.relative_to(root)),
 'intel_source_sha256':hashlib.sha256(intel.read_bytes()).hexdigest(),
 'reference_receipt_sha256':hashlib.sha256(source_receipt.read_bytes()).hexdigest() if source_receipt.exists() else None,
 'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'outputs':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
             for p in [out/'background_architecture.pdf',out/'background_architecture.svg',r/'background_architecture.png']}}
(r/'figure.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('BACKGROUND ARCHITECTURE FIGURE GENERATED; no new performance measurements')
