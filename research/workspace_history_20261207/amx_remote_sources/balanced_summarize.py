"""Summarize paired process ratios; preserve every shape and regression."""
from pathlib import Path
import hashlib,json,math,statistics,sys
assert Path('/.dockerenv').exists();root=Path('/workspace');r=root/'reports/kda_system';inputs={}
def load(p):
 x=json.loads(p.read_text());assert x['complete'],p;inputs[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest();return x
def gm(v):return math.exp(statistics.mean(math.log(x) for x in v))
plan=load(r/'head_shape/plan.json');runs={}
for row in plan['commands']:
 x=load(root/row['output']);runs[x['cores'],x['rep'],x['isa']]={ (z['case'],z['heads']):z for z in x['rows']}
keys=list(runs[32,0,'default']);rows=[]
for case,H in keys:
 for cores in plan['cores']:
  reps=[]
  for rep in range(3):
   d=runs[cores,rep,'default'][case,H]['variants'];a=runs[cores,rep,'avx512'][case,H]['variants'];same=min(d[f'materialized{c}']['median_ms'] for c in [16,32,64]);cpu={k:v['median_ms'] for k,v in d.items() if not k.startswith(('direct','core'))};cpu.update({'capped_'+k:v['median_ms'] for k,v in a.items() if not k.startswith('core')});strong=min(cpu.values());direct=d['direct64']['median_ms'];core_base=min(d['core_materialized']['median_ms'],d['core_simd']['median_ms'],a['core_materialized']['median_ms'],a['core_policy']['median_ms'])
   reps.append({'rep':rep,'direct64_ms':direct,'same_amx_best_ms':same,'best_cpu_name':min(cpu,key=cpu.get),'best_cpu_ms':strong,'same_amx_speedup':same/direct,'cpu_speedup':strong/direct,'core_speedup':core_base/d['core_policy']['median_ms'],'core_policy_ms':d['core_policy']['median_ms']})
  rows.append({'case':case,'heads':H,'cores':cores,'lengths':runs[cores,0,'default'][case,H]['lengths'],'replicates':reps,**{k:statistics.median(z[k] for z in reps) for k in ['same_amx_speedup','cpu_speedup','core_speedup','direct64_ms','core_policy_ms']},'all_three_same_amx_ge130':all(z['same_amx_speedup']>=1.3 for z in reps),'all_three_cpu_ge130':all(z['cpu_speedup']>=1.3 for z in reps)})
agg=[]
for cores in plan['cores']:
 for H in plan['heads']:
  selected=[z for z in rows if z['cores']==cores and z['heads']==H and z['case']!='replayed_decode_b4'];agg.append({'cores':cores,'heads':H,'cases':len(selected),**{k+'_gm':gm([z[k] for z in selected]) for k in ['same_amx_speedup','cpu_speedup','core_speedup']},'same_amx_robust_passes':sum(z['all_three_same_amx_ge130'] for z in selected),'cpu_robust_passes':sum(z['all_three_cpu_ge130'] for z in selected)})
kernel_summary={'complete':True,'rows':rows,'aggregates':agg,'input_hashes':inputs.copy()}
(r/'head_shape/summary.json').write_text(json.dumps(kernel_summary,indent=2)+'\n')
if '--kernel-only' in sys.argv:
 native=[z for z in rows if z['case']!='replayed_decode_b4']
 print('NATIVE ROBUST SAME-AMX',sum(z['all_three_same_amx_ge130'] for z in native),'CPU',sum(z['all_three_cpu_ge130'] for z in native))
 print('PEAK SAME-AMX',max(native,key=lambda z:z['same_amx_speedup']))
 print('AGGREGATES',agg)
 raise SystemExit
layer_plan=load(r/'complete_layer/plan.json');layers={}
for row in layer_plan['commands']:
 x=load(root/row['output']);layers[x['cores'],x['rep']]={z['case']:z for z in x['rows']}
lrows=[]
for case in layers[32,0]:
 for cores in plan['cores']:
  reps=[]
  for rep in range(3):
   z=layers[cores,rep][case];v=z['variants'];best=min((t['median_ms'],n) for n,t in v.items() if n!='policy');reps.append({'rep':rep,'policy_ms':v['policy']['median_ms'],'best_control_ms':best[0],'best_control':best[1],'speedup':best[0]/v['policy']['median_ms']})
  lrows.append({'case':case,'cores':cores,'lengths':layers[cores,0][case]['lengths'],'replicates':reps,'policy_ms':statistics.median(z['policy_ms'] for z in reps),'speedup':statistics.median(z['speedup'] for z in reps)})
lagg=[{'cores':c,'native_layer_gm':gm([z['speedup'] for z in lrows if z['cores']==c and z['case']!='replayed_decode_b4'])} for c in plan['cores']]
positive=[];profiles=[]
positive_manifest=r/'complete_layer/positive/manifest.json'
if positive_manifest.exists() and json.loads(positive_manifest.read_text()).get('complete'):
 pp=load(r/'complete_layer/positive/plan.json');load(r/'complete_layer/positive/followup_plan.json');load(r/'complete_layer/positive_capture.json');load(r/'complete_layer/positive_validation.json');pv={}
 for cmd in pp['commands']:
  x=load(root/cmd['output']);pv[x['cores'],x['rep']]=x['rows'][0]
 for c in plan['cores']:
  reps=[]
  for rep in range(3):
   v=pv[c,rep]['variants'];best=min((t['median_ms'],n) for n,t in v.items() if n!='policy');reps.append({'rep':rep,'policy_ms':v['policy']['median_ms'],'best_control_ms':best[0],'best_control':best[1],'speedup':best[0]/v['policy']['median_ms']})
  positive.append({'case':'four_requests','cores':c,'lengths':[256]*4,'replicates':reps,'policy_ms':statistics.median(z['policy_ms'] for z in reps),'speedup':statistics.median(z['speedup'] for z in reps),'classification':'Posthoc full-layer transfer follow-up, candidate unchanged'})
for c in [32,96]:
 pp=r/'complete_layer'/f'profile_c{c}.json'
 if pp.exists():profiles.append(load(pp))
c64=[]
cm=r/'complete_layer/c64_confirm/manifest.json'
if cm.exists() and json.loads(cm.read_text()).get('complete'):
 cp=load(r/'complete_layer/c64_confirm/plan.json')
 for cmd in cp['commands']:
  x=load(root/cmd['output']);v=x['rows'][0]['variants'];c64.append({'rep':x['rep'],'cores':x['cores'],'direct64_ms':v['direct64']['median_ms'],'materialized64_ms':v['materialized64']['median_ms'],'speedup':v['materialized64']['median_ms']/v['direct64']['median_ms']})
result={'complete':True,'head_shape_rows':rows,'head_shape_aggregates':agg,'complete_layer_rows':lrows,'complete_layer_aggregates':lagg,'c64_layer_confirmation':c64,'positive_layer_rows':positive,'layer_profiles':profiles,'followup_layer_processes':15 if positive else 0,'input_hashes':inputs,'native_shape_count':140,'total_shape_count':160,'kernel_processes':30,'layer_processes':15,'threshold_semantics':'1.30x speedup equals 23.08% latency reduction; primary fixed direct C64, no posthoc per-shape chunk selection','scope':'Balanced-core image/head geometry and one genuine trained complete decoder layer, with all losses. Not complete-model inference or SLO.'};(r/'balanced_summary.json').write_text(json.dumps(result,indent=2)+'\n')
lines=['# Balanced head/core and complete-layer results','','Core allocations distribute [32,48,64,80,96] workers over three user-supplied domains; verified one worker per physical CPU. No host isolation. Primary heads [12,24,48,96] are contiguous native trained head subsets, not separately trained models or inferred TP degrees.','', 'Candidate: fixed direct C64 outgoing and unchanged C32/SIMD complete-core policy. Matched same-AMX control chooses its best of C16/C32/C64; strong CPU controls include capped BF16. Ratios below aggregate medians of three independent-process paired ratios. All raw shapes and all losses retained.','','| cores | local heads | outgoing / same AMX GM | outgoing / best CPU GM | complete core / tested controls GM | robust >=1.30x same AMX cases / 7 |','|---:|---:|---:|---:|---:|---:|']
for z in agg:lines.append(f"| {z['cores']} | {z['heads']} | {z['same_amx_speedup_gm']:.3f} | {z['cpu_speedup_gm']:.3f} | {z['core_speedup_gm']:.3f} | {z['same_amx_robust_passes']} |")
lines+=['','Complete trained K3 dense decoder layer0 (~2.18 GiB weights): input RMS, full QKV/gate projections, three causal depthwise convolutions, KDA, output gate RMS/projection, learned Attention Residual, post norm, dense SiTU MLP. Three newly captured image cases and one nonzero-state B4 predetermined continuation. Reference preserves upstream Python decoder/attention/MLP methods, replacing GPU-only primitives with CPU equations and independent FP64 KDA. New 32-worker vision captures differ from historical traces and are validated separately.','','| cores | native complete-layer GM |','|---:|---:|']
for z in lagg:lines.append(f"| {z['cores']} | {z['native_layer_gm']:.3f} |")
lines+=['','| workload | cores | complete layer policy ms | speedup vs best layer control |','|---|---:|---:|---:|']
for z in lrows+positive:lines.append(f"| {z['case']} | {z['cores']} | {z['policy_ms']:.3f} | {z['speedup']:.3f} |")
lines+=['','The four_requests full-layer rows are a posthoc follow-up on the winning primary kernel workload; original candidate and all five core budgets retained. Phase profiles are single-process diagnostics, not replicated speedup evidence. Kernel speedup does not imply full-model SLO or answer quality. Single layer0 is not repeated as distinct trained layers. Historical 16-worker/TP measurements remain supplemental and use different affinity/runtime; no cross-setting speedup is computed.']
(r/'head_shape/RESULTS.md').write_text('\n'.join(lines)+'\n');start=next(i for i,line in enumerate(lines) if line.startswith('Complete trained K3'))
(r/'complete_layer/RESULTS.md').write_text('# Complete trained decoder layer0\n\n'+'\n'.join(lines[start:])+'\n')
sys.path.insert(0,str(root/'.cache/research_py'));import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt;import numpy as np
plt.rcParams.update({'font.size':9,'pdf.fonttype':42});fig,axes=plt.subplots(1,3,figsize=(7.1,2.8))
for ax,key,title in zip(axes,['same_amx_speedup_gm','cpu_speedup_gm','core_speedup_gm'],['Outgoing / same AMX','Outgoing / tested CPU','Complete KDA core']):
 values=np.array([[next(z[key] for z in agg if z['cores']==c and z['heads']==h) for h in plan['heads']] for c in plan['cores']]);im=ax.imshow(values,vmin=.7,vmax=1.5,cmap='RdYlGn',aspect='auto');ax.set_xticks(range(4),plan['heads']);ax.set_yticks(range(5),plan['cores']);ax.set_xlabel('Local QKV heads');ax.set_ylabel('Balanced physical cores' if ax is axes[0] else '',fontsize=8);ax.set_title(title,fontsize=8);ax.tick_params(labelsize=7.5)
 for i in range(5):
  for j in range(4):ax.text(j,i,f'{values[i,j]:.2f}',ha='center',va='center',fontsize=8)
fig.subplots_adjust(left=.09,right=.87,bottom=.23,top=.85,wspace=.28);cax=fig.add_axes([.90,.30,.013,.45]);bar=fig.colorbar(im,cax=cax);bar.set_label('Speedup (7 image cases, GM)',fontsize=7.5);bar.ax.tick_params(labelsize=7.5);fig.savefig(root/'paper/generated/balanced_geometry.pdf',bbox_inches='tight');plt.close(fig)
fig,ax=plt.subplots(figsize=(3.5,2.6))
for case in ['chat_square','large_observation','ragged_batch','replayed_decode_b4']:
 z=[t for t in lrows if t['case']==case];ax.plot([t['cores'] for t in z],[t['speedup'] for t in z],marker='o',label=case.replace('_',' '))
if positive:ax.plot([z['cores'] for z in positive],[z['speedup'] for z in positive],marker='s',label='four requests (follow-up)')
ax.axhline(1,ls='--',color='gray');ax.axhline(1.3,ls=':',color='gray');ax.set_xticks(plan['cores']);ax.set_xlabel('Balanced physical cores');ax.set_ylabel('Complete-layer speedup');ax.legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(root/'paper/generated/complete_layer.pdf');plt.close(fig)
tex=['\\begin{table}[t]','\\centering\\small','\\caption{Balanced cores: fixed outgoing C64, H=96, seven image cases. Layer0 includes all trained operations, three image cases. Controls select their best tested implementation.}','\\label{tab:balanced}','\\begin{tabular}{rrrrr}\\toprule','Cores & Out/AMX & Out/CPU & KDA core & Layer0\\\\\\midrule']
for c in plan['cores']:
 z=next(t for t in agg if t['cores']==c and t['heads']==96);layer=next(t for t in lagg if t['cores']==c);tex.append(f"{c} & {z['same_amx_speedup_gm']:.2f} & {z['cpu_speedup_gm']:.2f} & {z['core_speedup_gm']:.2f} & {layer['native_layer_gm']:.2f}\\\\")
tex+=['\\bottomrule\\end{tabular}','\\end{table}'];(root/'paper/generated/balanced_table.tex').write_text('\n'.join(tex)+'\n')
diag=[]
if profiles:
 diag=[r'\begin{table}[h]',r'\centering\small',r'\caption{Single-process full-layer diagnostics (milliseconds). Seven sequential split-layer windows per case. Component medians are not additive estimates of the independently measured whole-layer run.}',r'\begin{tabular}{rrrrrr}\toprule',r'Cores & Tokens & Input preparation & KDA core & Output/residual/MLP & Split-layer total\\\midrule']
 for profile in profiles:
  for z in profile['rows']:
   v=z['component_medians_ms'];diag.append(f'{profile["cores"]} & {sum(z["lengths"])} & {v["input_norm_QKV_conv_gates_ms"]:.2f} & {v["KDA_core_ms"]:.2f} & {v["output_norm_projection_residual_MLP_ms"]:.2f} & {v["whole_split_layer_ms"]:.2f}'+r'\\')
 diag+=[r'\bottomrule\end{tabular}\end{table}']
if c64:
 diag+=[r'\begin{table}[h]\centering\small',r'\caption{Separate C64 complete-layer confirmation on four 256-token requests, H=96 and 32 balanced workers. Canonical direct C64 and materialized C64 use the same chunk; all other trained operations match. Three process repetitions, seven windows each.}',r'\begin{tabular}{rrrr}\toprule',r'Process & Direct C64 ms & Materialized C64 ms & Ratio\\\midrule']
 for z in c64:diag.append(f'{z["rep"]+1} & {z["direct64_ms"]:.2f} & {z["materialized64_ms"]:.2f} & {z["speedup"]:.3f}'+r'\\')
 diag+=[r'\bottomrule\end{tabular}\end{table}']
(root/'paper/generated/layer_diagnostics.tex').write_text('\n'.join(diag)+'\n')
print('BALANCED SUMMARY',agg,lagg,flush=True)
