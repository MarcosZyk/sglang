"""Render evidence-derived paper assets; no experiments or policy fitting."""
from pathlib import Path
import hashlib,json,math,statistics,sys
assert Path('/.dockerenv').exists()
from optimality_common import ROOT,REPORT,CHUNKS,TILES
root=ROOT;r=REPORT;g=root/'paper/generated';s=json.loads((r/'summary.json').read_text());assert s['complete'];audit=json.loads((r/'audit.json').read_text());assert audit['summary_sha256']==hashlib.sha256((r/'summary.json').read_bytes()).hexdigest()
sys.path.insert(0,str(root/'.cache/research_py'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':7,'pdf.fonttype':42,'ps.fonttype':42})
med=statistics.median
gm=lambda x:math.exp(statistics.mean(math.log(v) for v in x))
runs={}
for phase in ['evaluation','factorial','core']:
 for P in [32,48,64,80,96]:
  for rep in range(3):runs[phase,P,rep]={(x['case'],x['heads']):x for x in json.loads((r/f'{phase}_c{P}_r{rep}.json').read_text())['rows']}
cases=['chat_square','chat_document','large_observation','panorama','two_images_one_request','ragged_batch','four_requests'];labels=['Square\nT256','Document\nT384','Large image\nT1024','Panorama\nT768','Two images\nT512','Ragged B2\nT448','Requests B4\nT1024'];outputs={}
def save(fig,name):
 fig.savefig(g/f'{name}.pdf',bbox_inches='tight',pad_inches=.035)
 fig.savefig(r/f'{name}.png',dpi=220,bbox_inches='tight',pad_inches=.035);plt.close(fig)
 for p in [g/f'{name}.pdf',r/f'{name}.png']:outputs[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
def bars(ax,values,labels,colors):
 points=[med(v) for v in values];low=[m-min(v) for m,v in zip(points,values)];high=[max(v)-m for m,v in zip(points,values)]
 ax.bar(np.arange(len(values)),points,color=colors,width=.67,yerr=[low,high],capsize=2,linewidth=.6,error_kw={'linewidth':.7})
 ax.set_xticks(np.arange(len(values)),labels);ax.set_ylabel('Latency (ms)');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
fig,axs=plt.subplots(1,2,figsize=(7.05,2.25),sharey=True)
short=['Square','Doc','Large','Wide','2 img','Ragged','B4']
for ax,strong in zip(axs,[False,True]):
 methods=['Previous','CPU16','Model'] if not strong else ['Generic lean','Model']
 colors=['#90989d','#34434d','#2876a5'] if not strong else ['#34434d','#2876a5']
 width=.24 if not strong else .33
 for i,(method,color) in enumerate(zip(methods,colors)):
  values=[]
  for case in cases:
   if strong:
    row=next(z for z in s['generic_lean_rows'] if z['case']==case and z['heads']==96 and z['cores']==32)
    v=[z['generic_lean_ms' if method=='Generic lean' else 'selected_ms'] for z in row['replicates']]
   else:
    row=next(z for z in s['rows'] if z['case']==case and z['heads']==96 and z['cores']==32)
    v=[z[{'Previous':'old_direct64_ms','CPU16':'CPU_ms','Model':'policy_ms'}[method]] for z in row['replicates']]
   values.append(v)
  points=[med(v) for v in values]
  ax.bar(np.arange(7)+(i-(len(methods)-1)/2)*width,points,width=width,color=color,label=method,yerr=[[m-min(v) for m,v in zip(points,values)],[max(v)-m for m,v in zip(points,values)]],capsize=1.2,error_kw={'linewidth':.6})
 ax.set_xticks(np.arange(7),short,rotation=30,ha='right');ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.legend(ncol=len(methods),loc='upper left',frameon=False,fontsize=6.5)
 ax.set_title('(b) Same scratch, full tuned grid' if strong else '(a) Original implementation controls')
peak=max(v['old_direct64_ms'] for z in s['rows'] if z['native'] and z['cores']==32 and z['heads']==96 for v in z['replicates'])
axs[0].set_ylim(0,peak*1.30);axs[0].set_ylabel('Outgoing latency (ms)');fig.tight_layout(pad=.4,w_pad=.5);save(fig,'optimality_kernel')
fig,axs=plt.subplots(1,2,figsize=(7.05,2.2),gridspec_kw={'width_ratios':[1,1.75]});key=('four_requests',96)
times=[{k:v['median_ms'] for k,v in runs['factorial',32,rep][key]['variants'].items()} for rep in range(3)]
names=['factor_WD','factor_W','factor_D','components_0'];bars(axs[0],[[t[k] for t in times] for k in names],['Both','W only','Delta only','Neither'],['#888f95','#9bab9c','#8eb1c4','#2876a5']);axs[0].set_title('(a) FP32 materializations');axs[0].tick_params(axis='x',labelsize=7)
flags=[0,16,4,8,20,24,12,28];labs=['None','S','T','P','S+T','S+P','T+P','All'];bars(axs[1],[[t[f'components_{f}'] for t in times] for f in flags],labs,['#8c959b']+['#92b7cd']*6+['#2876a5']);axs[1].set_title('(b) Scratch / transpose / paired scan');fig.tight_layout(pad=.55);save(fig,'optimality_ablation')
fig,axs=plt.subplots(1,3,figsize=(7.05,2.2),gridspec_kw={'width_ratios':[1,1,1.25]})
for ax,P,H,title in [(axs[0],96,12,'(a) H12, 96 cores'),(axs[1],32,96,'(b) H96, 32 cores')]:
 key=('large_observation',H);matrix=np.array([[med(runs['evaluation',P,rep][key]['variants'][f'grid_C{C}_V{V}']['median_ms'] for rep in range(3)) for C in CHUNKS] for V in TILES]);ax.imshow(matrix,cmap='Blues',aspect='auto',vmin=matrix.min()*.5,vmax=matrix.max()*1.12)
 for vi in range(4):
  for ci in range(4):ax.text(ci,vi,f'{matrix[vi,ci]:.3f}',ha='center',va='center',fontsize=6.5,color='white' if matrix[vi,ci]>matrix.min()+.75*(matrix.max()-matrix.min()) else '#24313a')
 selected=runs['evaluation',P,0][key]['selected'];ci=CHUNKS.index(selected['chunk']);vi=TILES.index(selected['rows']);ax.add_patch(Circle((ci,vi),.43,fill=False,edgecolor='#e88b20',linewidth=1.5))
 vi,ci=np.unravel_index(np.argmin(matrix),matrix.shape);ax.plot(ci+.30,vi-.31,'*',color='#e88b20',markersize=6)
 ax.set_xticks(range(4),CHUNKS);ax.set_yticks(range(4),TILES);ax.set_xlabel('Chunk C');ax.set_ylabel('Value rows');ax.set_title(title+'\nLarge image: cell latency (ms)',fontsize=7.5)
for case,label,color in [('large_observation','Large image','#2876a5'),('ragged_batch','Ragged B2','#d88952')]:
 row=next(z for z in s['core'] if z['case']==case and z['heads']==96 and z['cores']==32)
 y=[row['latency_ms'][f'core_grid_C{C}'] for C in CHUNKS];axs[2].plot(range(4),y,marker='o',markersize=3,linewidth=1,color=color,label=label)
axs[2].set_xticks(range(4),CHUNKS);axs[2].set_xlabel('Complete-core chunk C');axs[2].set_ylabel('Core latency (ms)');axs[2].set_title('(c) Additional solve tradeoff\nH96, 32 cores',fontsize=7.5);axs[2].grid(axis='y',alpha=.2);axs[2].legend(frameon=False);fig.tight_layout(pad=.45,w_pad=.4);save(fig,'optimality_search')
macros={
 'OptCPUGM':s['native']['CPU_speedup_GM'],'OptCPUMin':s['native']['CPU_speedup_range'][0],'OptCPUMax':s['native']['CPU_speedup_range'][1],'OptPreviousGM':s['native']['old_direct64_speedup_GM'],'OptFixedGM':s['native']['fixed64_speedup_GM'],'OptRobust':s['native']['robust_1_30'],'OptRegressions':s['native']['regressions'],'OptStressRegressions':s['stress']['regressions'],'OptStressGM':s['stress']['CPU_speedup_GM'],'OptRegretMedian':s['native']['regret_median'],'OptRegretPercentile':s['native']['regret_p95'],'OptRegretMax':s['native']['regret_max'],'OptModelAPE':s['model_prediction']['native_median_APE_percent'],'OptComponentsGM':gm(z['individual_speedups']['combined'] for z in s['factorial']),'OptScratchGM':gm(z['conditional_speedups']['scratch'] for z in s['factorial']),'OptTransposeGM':gm(z['conditional_speedups']['transpose'] for z in s['factorial']),'OptPairGM':gm(z['conditional_speedups']['pair'] for z in s['factorial']),'OptCoreMin':min(z['speedup_old'] for z in s['core']),'OptCoreMax':max(z['speedup_old'] for z in s['core']),'OptLayerMin':min(z['speedup_old'] for z in s['layer']),'OptLayerMax':max(z['speedup_old'] for z in s['layer']),'OptValidationCount':json.loads((r/'validation.json').read_text())['check_count'],'OptServingCount':len(json.loads((r/'serving_semantics.json').read_text())['checks'])}
macros.update({'OptLeanGM':s['generic_lean']['GM'],'OptLeanMin':s['generic_lean']['range'][0],'OptLeanMax':s['generic_lean']['range'][1],'OptLeanRobust':s['generic_lean']['robust_1_30'],'OptLeanRegressions':s['generic_lean']['regressions']})
ints={'OptRobust','OptRegressions','OptStressRegressions','OptValidationCount','OptServingCount','OptLeanRobust','OptLeanRegressions'}
(g/'optimality_macros.tex').write_text(''.join('\\newcommand{\\'+k+'}{'+(str(v) if k in ints else f'{v:.3f}')+'}\n' for k,v in macros.items()))
scale=[r'\begin{table}[t]\centering\small',r'\caption{Outgoing latency GMs over 28 image/head cells per budget, ms. Primary and strong-control campaigns are separate; Selected is the same frozen policy, timed freshly in each.}\label{tab:opt-scaling}',r'\begin{tabular}{@{}rrrrrr@{}}\toprule & \multicolumn{3}{c}{Primary campaign} & \multicolumn{2}{c}{Strong control}\\ Cores & Previous & CPU16 & Selected & Lean & Selected\\\midrule']
for P in [32,48,64,80,96]:
 cells=[z for z in s['rows'] if z['native'] and z['cores']==P];lean=[z for z in s['generic_lean_rows'] if z['cores']==P]
 scale.append(f'{P} & {gm(med(v["old_direct64_ms"] for v in z["replicates"]) for z in cells):.3f} & {gm(z["CPU_ms"] for z in cells):.3f} & {gm(z["policy_ms"] for z in cells):.3f} & {gm(z["generic_lean_ms"] for z in lean):.3f} & {gm(z["selected_ms"] for z in lean):.3f}'+r'\\')
scale+=[r'\bottomrule\end{tabular}\end{table}'];(g/'optimality_scaling_table.tex').write_text('\n'.join(scale)+'\n')
trans=['\\begin{table}[t]\\centering\\small','\\caption{Complete-core and trained-layer latency GMs, ms. Core aggregates eight image/head cells per budget; layer aggregates the three image cases, excluding replay. Old is the previous C32/SIMD policy; New enables three format/producer changes.}\\label{tab:opt-transfer}','\\begin{tabular}{@{}rrrrr@{}}\\toprule & \\multicolumn{2}{c}{Core (ms)} & \\multicolumn{2}{c}{Layer (ms)}\\\\ Cores & Old & New & Old & New\\\\\\midrule']
for P in [32,48,64,80,96]:
 core=[z for z in s['core'] if z['cores']==P];layer=[z for z in s['layer'] if z['cores']==P and all(L>1 for L in z['lengths'])]
 a,b=gm(z['old_ms'] for z in core),gm(z['new_ms'] for z in core);c,d=(f'{gm(z["old_ms"] for z in layer):.1f}',f'{gm(z["new_ms"] for z in layer):.1f}') if layer else ('--','--');trans.append(f'{P} & {a:.3f} & {b:.3f} & {c} & {d}\\\\')
trans+=['\\bottomrule\\end{tabular}\\end{table}'];(g/'optimality_transfer_table.tex').write_text('\n'.join(trans)+'\n')
tex=['\\subsection{Complete new campaign results}','The new campaign contains '+f'{s["window_count"]:,}'+' raw timing windows and '+f'{s["median_count"]:,}'+' process medians. All records, reset/validation checks, selected control memberships and predictions are exported as CSV/JSON. Calibration and evaluation are separate. The complete numerical validator and installed-wrapper tests are pinned with source hashes.','\\paragraph{Prediction and optimality gap.} Native and stress median absolute prediction errors are '+f'{s["model_prediction"]["native_median_APE_percent"]:.2f}'+'\\% and '+f'{s["model_prediction"]["stress_median_APE_percent"]:.2f}'+'\\%; all-space p95 error is '+f'{s["model_prediction"]["all_p95_APE_percent"]:.2f}'+'\\%. Trained policy regret median/p95/max is '+f'{s["native"]["regret_median"]:.3f}/{s["native"]["regret_p95"]:.3f}/{s["native"]["regret_max"]:.3f}'+'. These errors prevent a claim of measured/global optimality.']
tex+=['\\begin{table*}[t]\\centering\\small\\caption{Outgoing factorial GMs over seven images for each H/core setting, in ms. Flags denote scratch S, transpose T and pair P. All eight combinations are measured; conditional effects are not additive.}\\label{tab:opt-factorial}','\\begin{tabular}{@{}rrrrrrrrrr@{}}\\toprule H & Cores & None & S & T & P & S+T & S+P & T+P & All\\\\\\midrule']
for H in [12,96]:
 for P in [32,48,64,80,96]:
  cells=[z for z in s['factorial'] if z['heads']==H and z['cores']==P];values=[gm(z['latency_ms'][f'components_{f}'] for z in cells) for f in [0,16,4,8,20,24,12,28]];tex.append(f'{H} & {P} & '+' & '.join(f'{v:.3f}' for v in values)+'\\\\')
tex+=['\\bottomrule\\end{tabular}\\end{table*}']
for phase,label,columns in [('core','core','Cores & H & Case & Old ms & New ms & Old/New & Controls/New'),('layer','layer','Cores & H & Case & Old ms & New ms & Old/New & Controls/New')]:
 tex+=['\\begin{table*}[t]\\centering\\scriptsize\\caption{Complete '+label+' results: median process latencies and median process speedup ratios. Ratios need not equal the quotient of displayed medians; CSVs retain three-process ranges.}\\label{tab:opt-'+label+'-all}','\\begin{tabular}{@{}rrlrrrr@{}}\\toprule '+columns+'\\\\\\midrule']
 for z in s[phase]:tex.append(f'{z["cores"]} & {z["heads"]} & '+z['case'].replace('_','\\_')+f' & {z["old_ms"]:.3f} & {z["new_ms"]:.3f} & {z["speedup_old"]:.3f} & {z["speedup_controls"]:.3f}\\\\')
 tex+=['\\bottomrule\\end{tabular}\\end{table*}']
tex += ['\\paragraph{Stronger generic-lean control.} A later independent campaign keeps the previously frozen model and candidate unchanged. It gives conventional scan/gather the same outgoing-specific workspace and exhaustively tunes all 16 chunk/value-row configurations. The selected optimized path has '+f'{s["generic_lean"]["GM"]:.3f}'+'$\\times$ GM speedup, range '+f'{s["generic_lean"]["range"][0]:.3f}--{s["generic_lean"]["range"][1]:.3f}'+'$\\times$, with '+str(s['generic_lean']['robust_1_30'])+'/140 cells at least 1.30 in all three processes and '+str(s['generic_lean']['regressions'])+' median regressions. This control prevents attributing the result solely to unused complete-core scratch. Its timings are not pooled with the earlier CPU16 campaign.']
tex+=[r'\begin{table*}[t]\centering\small\caption{Stronger generic-lean control by head/core setting, latency GMs in ms over all seven images. Ratio GM uses per-process paired ratios, not a quotient of displayed GMs.}\label{tab:opt-lean-groups}',r'\begin{tabular}{@{}rrrrr@{}}\toprule H & Cores & Generic lean ms & Selected ms & Speedup GM\\\midrule']
for H in [12,24,48,96]:
 for P in [32,48,64,80,96]:
  z=[v for v in s['generic_lean_rows'] if v['heads']==H and v['cores']==P]
  tex.append(f'{H} & {P} & {gm(v["generic_lean_ms"] for v in z):.3f} & {gm(v["selected_ms"] for v in z):.3f} & {gm(v["speedup"] for v in z):.3f}'+r'\\')
tex+=[r'\bottomrule\end{tabular}\end{table*}']
(g/'optimality_results.tex').write_text('\n'.join(tex)+'\n')
manifest={'complete':True,'new_benchmarks':False,'summary_sha256':hashlib.sha256((r/'summary.json').read_bytes()).hexdigest(),'generator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'outputs':outputs,'macro_values':macros,'scope':'Raw latency plots, factorials, complete finite grid examples and full core/layer tables. Historical paper data not overwritten.'};(r/'figures.json').write_text(json.dumps(manifest,indent=2)+'\n');print('MODEL-GUIDED EVALUATION FIGURES AND TABLES GENERATED')
