"""Compact, baseline-relative evaluation from verified completed observations.
No benchmark, policy fitting, timing reconstruction, or result selection.
"""
from pathlib import Path
import hashlib,json,math,statistics,sys
assert Path('/.dockerenv').exists()
root=Path('/workspace');report=root/'reports/kda_system/compact_evaluation_20261106';report.mkdir(exist_ok=True)
r=root/'reports/kda_system/optimality';g=root/'paper/generated'
s=json.loads((r/'summary.json').read_text());assert s['complete']
policy=json.loads((r/'policy.json').read_text())
sys.path.insert(0,str(root/'.cache/research_py'))
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
med=statistics.median
def gm(x):return math.exp(statistics.mean(math.log(v) for v in x))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.2,'axes.labelsize':7.2,'axes.titlesize':7.3,'legend.fontsize':6.5,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
outputs={};figdata={};blue='#28668c';orange='#c77738';gray='#677279'
def save(fig,name):
 for folder,suffix,kwargs in [(g,'.pdf',{}),(report,'.png',{'dpi':200})]:
  p=folder/(name+suffix);fig.savefig(p,bbox_inches='tight',pad_inches=.025,**kwargs);outputs[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
 plt.close(fig)
def decorate(ax):ax.axhline(1,color='#858585',linewidth=.6,linestyle='--');ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True)
# Strong denominator first. One panel addresses length/tails, the other trained transfer geometries.
fig,axes=plt.subplots(1,2,figsize=(7.0,1.95),gridspec_kw={'width_ratios':[1,1.55]})
shapes=['tail17','tail65','tail257','long_burst'];vals=[]
for name in shapes:
 row=next(z for z in s['rows'] if z['case']==name and z['heads']==96 and z['cores']==32)
 vals.append([p['CPU_speedup'] for p in row['replicates']])
points=[med(x) for x in vals]
axes[0].errorbar(range(4),points,yerr=[[m-min(v) for m,v in zip(points,vals)],[max(v)-m for m,v in zip(points,vals)]],color=blue,marker='o',markersize=3,linewidth=1,elinewidth=.6,capsize=1.5)
axes[0].set_xticks(range(4),['17','65','257','2049']);axes[0].set_xlabel('Tokens in one stream');axes[0].set_ylabel('Control / optimized time');axes[0].set_title('(a) Held-out lengths; CPU controls')
names=['chat_square','chat_document','two_images_one_request','panorama','large_observation','ragged_batch','four_requests'];labels=['256','384','512','768','1024','64+\n384','4×256']
for i,(strong,color,label) in enumerate([(True,blue,'Tuned lean'),(False,orange,'CPU controls')]):
 vals=[]
 for name in names:
  row=next(z for z in (s['generic_lean_rows'] if strong else s['rows']) if z['case']==name and z['heads']==96 and z['cores']==32)
  vals.append([z['speedup'] if strong else z['CPU_speedup'] for z in row['replicates']])
 points=[med(v) for v in vals];x=np.arange(7)+(i-.5)*.32
 axes[1].bar(x,points,width=.30,color=color,label=label,yerr=[[m-min(v) for m,v in zip(points,vals)],[max(v)-m for m,v in zip(points,vals)]],capsize=1,error_kw={'linewidth':.5})
 figdata[label]=dict(cases=names,process_ratios=vals)
axes[1].set_xticks(range(7),labels);axes[1].set_xlabel('Tokens per stream (last two: multiple streams)');axes[1].set_title('(b) Trained activations; two control families');axes[1].legend(ncol=2,frameon=False,loc='upper left')
for ax in axes:decorate(ax);ax.set_ylim(0,max(2.15,ax.get_ylim()[1]*1.12))
fig.tight_layout(pad=.35,w_pad=.6);save(fig,'compact_kernel')
# Relative resource sensitivity, with the same denominator at every point.
fig,ax=plt.subplots(figsize=(3.38,1.78));cores=[32,48,64,80,96]
for H,color,marker in [(12,gray,'x'),(24,'#a48661','^'),(48,'#68a1a5','s'),(96,blue,'o')]:
 y=[gm(z['speedup'] for z in s['generic_lean_rows'] if z['heads']==H and z['cores']==P) for P in cores]
 ax.plot(cores,y,label=f'H{H}',color=color,marker=marker,markersize=3,linewidth=.9)
ax.set_xticks(cores);ax.set_ylim(.95,1.55);ax.set_xlabel('Physical cores');ax.set_ylabel('Tuned lean / optimized time');ax.legend(ncol=4,frameon=False,fontsize=6,loc='upper right');decorate(ax);fig.tight_layout(pad=.3);save(fig,'compact_parallelism')
# Complete factorial expressed relative to None. All 70 settings remain in the aggregate.
flags=[0,16,4,8,20,24,12,28];labels=['None','S','T','P','ST','SP','TP','STP'];factor={}
for P in cores:
 for rep in range(3):factor[P,rep]={(z['case'],z['heads']):z for z in json.loads((r/f'factorial_c{P}_r{rep}.json').read_text())['rows']}
fig,ax=plt.subplots(figsize=(3.38,1.78))
for H,color,marker in [(12,gray,'^'),(96,blue,'o')]:
 y=[]
 for f in flags:
  ratios=[]
  for P in cores:
   for name in names:
    rp=[]
    for rep in range(3):
     v=factor[P,rep][name,H]['variants'];rp.append(v['components_0']['median_ms']/v[f'components_{f}']['median_ms'])
    ratios.append(med(rp))
  y.append(gm(ratios))
 ax.plot(range(8),y,color=color,marker=marker,label=f'H{H}',markersize=3,linewidth=.9)
 figdata[f'factorial_H{H}']=dict(flags=flags,ratios=y)
ax.set_xticks(range(8),labels);ax.set_ylim(.95,max(ax.get_ylim()[1]*1.08,1.45));ax.set_xlabel('Enabled components');ax.set_ylabel('None / enabled time');ax.legend(frameon=False,ncol=2);decorate(ax);fig.tight_layout(pad=.3);save(fig,'compact_ablation')
# Full configuration grid normalized to its measured best, plus core chunk tradeoff.
chunks=[16,32,64,128];tiles=chunks
fig,axes=plt.subplots(1,3,figsize=(7.0,1.86),gridspec_kw={'width_ratios':[1,1,1.15]})
for ax,P,H,title in [(axes[0],96,12,'(a) Few heads: H12 / 96 cores'),(axes[1],32,96,'(b) Many heads: H96 / 32 cores')]:
 runs=[json.loads((r/f'evaluation_c{P}_r{rep}.json').read_text()) for rep in range(3)]
 rows=[next(z for z in j['rows'] if z['case']=='large_observation' and z['heads']==H) for j in runs]
 matrix=np.array([[med(z['variants'][f'grid_C{C}_V{V}']['median_ms'] for z in rows) for C in chunks] for V in tiles]);ratio=matrix/matrix.min()
 ax.imshow(ratio,cmap='Blues',aspect='auto',vmin=1,vmax=max(1.8,float(ratio.max())))
 for vi in range(4):
  for ci in range(4):ax.text(ci,vi,f'{ratio[vi,ci]:.2f}',ha='center',va='center',fontsize=6.3,color='white' if ratio[vi,ci]>1+.7*(ratio.max()-1) else '#26333a')
 sel=rows[0]['selected'];ci=chunks.index(sel['chunk']);vi=tiles.index(sel['rows']);ax.add_patch(Circle((ci,vi),.43,fill=False,edgecolor=orange,linewidth=1.3))
 vi,ci=np.unravel_index(np.argmin(matrix),matrix.shape);ax.plot(ci+.29,vi-.3,'*',color=orange,markersize=5)
 ax.set_xticks(range(4),chunks);ax.set_yticks(range(4),tiles);ax.set_xlabel('Chunk length');ax.set_ylabel('Value rows');ax.set_title(title,fontsize=6.8)
 figdata[f'grid_H{H}_P{P}']=dict(latency_ms=matrix.tolist(),relative_to_best=ratio.tolist(),selected=sel)
for name,color,label in [('large_observation',blue,'L1024'),('ragged_batch',orange,'L64+384')]:
 row=next(z for z in s['core'] if z['case']==name and z['heads']==96 and z['cores']==32);v=row['latency_ms'];y=[v['core_grid_C32']/v[f'core_grid_C{C}'] for C in chunks]
 axes[2].plot(range(4),y,marker='o',markersize=3,color=color,label=label,linewidth=.9)
axes[2].set_xticks(range(4),chunks);axes[2].set_xlabel('Complete-core chunk');axes[2].set_ylabel('C32 / selected chunk time');axes[2].set_title('(c) Complete-core tradeoff',fontsize=6.8);axes[2].legend(frameon=False,fontsize=6);decorate(axes[2]);fig.tight_layout(pad=.3,w_pad=.5);save(fig,'compact_configuration')
# Transfer table shows ratios; a separate three-row scale table supplies actual milliseconds.
tex=[r'\begin{table}[t]\centering\small',r'\caption{Integrated-path speedups over the previous C32/SIMD core. Each cell is a GM of per-case median process ratios; layer aggregates three trained inputs. Whole-head ownership is retained.}\label{tab:compact-transfer}',r'\begin{tabular}{@{}rrr@{}}\toprule Cores & Complete KDA & K3 layer\\ \midrule']
for P in [32,64,96]:
 core=[z['speedup_old'] for z in s['core'] if z['cores']==P];layer=[z['speedup_old'] for z in s['layer'] if z['cores']==P and all(L>1 for L in z['lengths'])]
 tex.append(f'{P} & {gm(core):.3f}$\\times$ & {gm(layer):.3f}$\\times$'+r'\\')
tex += [r'\bottomrule\end{tabular}\end{table}'];(g/'compact_transfer.tex').write_text('\n'.join(tex)+'\n')
tex=[r'\begin{table}[h]\centering\small',r'\caption{Execution-scale check: one trained L1024 stream, H96, 32 cores. Actual medians of three process medians, ms; each row uses its own declared boundary.}\label{tab:compact-scale}',r'\begin{tabular}{@{}lrr@{}}\toprule Boundary & Baseline & Optimized\\ \midrule']
row=next(z for z in s['generic_lean_rows'] if z['case']=='large_observation' and z['heads']==96 and z['cores']==32)
tex.append(f'Outgoing / tuned lean & {row["generic_lean_ms"]:.3f} & {row["selected_ms"]:.3f}'+r'\\')
for key,label in [('core','Complete KDA / previous'),('layer','K3 layer / previous')]:
 row=next(z for z in s[key] if z['case']=='large_observation' and z['heads']==96 and z['cores']==32)
 tex.append(f'{label} & {row["old_ms"]:.3f} & {row["new_ms"]:.3f}'+r'\\')
tex += [r'\bottomrule\end{tabular}\end{table}'];(g/'compact_execution_scale.tex').write_text('\n'.join(tex)+'\n')
(report/'figures.json').write_text(json.dumps({'complete':True,'new_benchmarks':False,'summary_sha256':hashlib.sha256((r/'summary.json').read_bytes()).hexdigest(),'policy_sha256':hashlib.sha256((r/'policy.json').read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'outputs':outputs,'displayed_values':figdata,'interpretation':'Baseline / optimized elapsed time. Ratios below one are regressions. Control envelopes remain measured references rather than deployed adaptive policies. Original raw observations retained.'},indent=2)+'\n')
print('COMPACT BASELINE-RELATIVE FIGURES GENERATED',flush=True)
