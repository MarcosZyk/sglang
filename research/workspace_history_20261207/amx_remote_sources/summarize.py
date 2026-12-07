from pathlib import Path
import json,statistics,math,hashlib,os,sys
assert Path('/.dockerenv').exists()
sys.path.insert(0,'/workspace/.cache/research_py')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path('/workspace/reports/kda_system');out=Path('/workspace/paper/generated');out.mkdir(exist_ok=True)
def load(p):
 x=json.loads(p.read_text());assert x.get('complete'),p;return x
def gm(vals):return math.exp(statistics.mean(math.log(x) for x in vals))
def minimum(v,predicate):return min(((value['median_ms'],name) for name,value in v.items() if predicate(name)),key=lambda x:x[0])
def summarize(group,threads,caseid,extra=True):
 metrics=[]
 for rep in range(3):
  a=load(r/f'{group}_default_t{threads}_r{rep}.json')['rows'][caseid];b=load(r/f'{group}_avx512_t{threads}_r{rep}.json')['rows'][caseid];assert a['case']==b['case']
  av=a['variants'].copy();bv=b['variants'].copy()
  if extra:
   x=load(r/f'controls16_default_t{threads}_r{rep}.json')['rows'][caseid];y=load(r/f'controls16_avx512_t{threads}_r{rep}.json')['rows'][caseid];assert x['case']==a['case'] and y['case']==a['case'];av.update(x['variants']);bv.update(y['variants'])
  cpus=[minimum(av,lambda n:n.startswith(('cpu_','fp32_','dense_fp32_'))),minimum(bv,lambda n:not n.startswith('update_') and n!='old_pool_adapter')];base,base_name=min(cpus,key=lambda x:x[0]);base_group='default' if (base,base_name)==cpus[0] else 'avx512'
  updates=[minimum(av,lambda n:n.startswith('update_cpu')),minimum(bv,lambda n:n.startswith('update_'))];ub,ubname=min(updates,key=lambda x:x[0]);ugroup='default' if (ub,ubname)==updates[0] else 'avx512'
  c=a['variants']['policy']['median_ms'];u=a['variants']['update_fused64']['median_ms'];layout=a['variants']['update_transpose64']['median_ms']/u
  material_name='amx_32' if group=='trial' else 'materialized_amx_32';material=a['variants'][material_name]['median_ms']/a['variants']['canonical_32']['median_ms']
  metrics.append({'rep':rep,'core_cpu_ms':base,'core_cpu_method':base_name,'core_cpu_isa':base_group,'core_ms':c,'core_speedup':base/c,'update_cpu_ms':ub,'update_cpu_method':ubname,'update_cpu_isa':ugroup,'update_ms':u,'update_speedup':ub/u,'layout_speedup':layout,'canonical_core_vs_materialized':material})
 return {'case':a['case'],'threads':threads,'replicates':metrics,**{key:statistics.median(x[key] for x in metrics) for key in ['core_cpu_ms','core_ms','core_speedup','update_cpu_ms','update_ms','update_speedup','layout_speedup','canonical_core_vs_materialized']},'update_range':[min(x['update_speedup'] for x in metrics),max(x['update_speedup'] for x in metrics)],'core_range':[min(x['core_speedup'] for x in metrics),max(x['core_speedup'] for x in metrics)]}
plan=load(r/'run_manifest.json');p=json.loads((r/'plan.json').read_text());synthetic=[summarize('trial',t,i) for t in [16,64] for i in range(len(p['cases']))];native_data=load(r/'native_traces.json');native=[summarize('native',t,i,False) for t in [16,64] for i in range(len(native_data['rows']))]
result={'complete':True,'synthetic':synthetic,'native':native,'denominator':'Minimum tested default SIMD/portable/FP32 (including matrix coefficients) and all relevant ISA-disabled BF16/FP32 modes; outgoing includes C16/32/64; candidate fixed C64 stage/C32 policy. Additional C16/matrix controls only strengthen CPU denominator.','statistics':'Median of 3 process ratios, each from 7 windows; range is observed 3-process range. Cross-ISA groups are sequential, not paired.','plan_sha256':hashlib.sha256((r/'plan.json').read_bytes()).hexdigest()};(r/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
labels={'chat_square':'Square 448','chat_document':'Document','large_observation':'Square 896','panorama':'Panorama','two_images_one_request':'2 images/B1','ragged_batch':'Ragged B2','four_requests':'B4 square'}
plt.rcParams.update({'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(3.45,3.2));colors=['#2171b5','#d95f0e']
for j,t in enumerate([16,64]):
 vals=[x for x in native if x['threads']==t];ys=[i+(-.13 if j==0 else .13) for i in range(len(vals))];med=[x['update_speedup'] for x in vals];lo=[x['update_range'][0] for x in vals];hi=[x['update_range'][1] for x in vals];ax.errorbar(med,ys,xerr=[[m-l for m,l in zip(med,lo)],[h-m for h,m in zip(hi,med)]],fmt='o',capsize=2,color=colors[j],label=f'{t} workers')
ax.axvline(1,color='gray',lw=.8);ax.axvline(1.3,color='black',lw=.8,ls='--');ax.set_yticks(range(7),[labels[x['case']['name']] for x in native[:7]]);ax.invert_yaxis();ax.set_xlabel('CPU / direct AMX outgoing latency');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.18),ncol=2,fontsize=7.5,frameon=False);fig.tight_layout();fig.savefig(out/'native_speedup.pdf');fig.savefig(r/'native_speedup.png',dpi=160);plt.close(fig)
def label(c):
 ls=c['lengths'];text=(f'{len(ls)}x{ls[0]}' if len(ls)>1 and len(set(ls))==1 else '+'.join(map(str,ls)))
 if c['heads']!=96:text+=f" H{c['heads']}"
 if 'pool' in c:text+=f" P{c['pool']}"
 return text
fig,axs=plt.subplots(1,2,figsize=(6.75,4.8),sharey=True)
for ax,t in zip(axs,[16,64]):
 vals=[x for x in synthetic if x['threads']==t];ys=list(range(len(vals)));ax.plot([x['update_speedup'] for x in vals],ys,'o',color='#2171b5',label='Outgoing C64');ax.plot([x['core_speedup'] for x in vals],ys,'s',color='#d95f0e',ms=4,label='Complete core policy');ax.axvline(1,color='gray',lw=.8);ax.axvline(1.3,color='black',lw=.8,ls='--');ax.set_title(f'{t} workers');ax.set_xlabel('Best tested CPU / AMX latency');ax.grid(axis='x',alpha=.2)
axs[0].set_yticks(range(20),[label(x['case']) for x in synthetic[:20]]);axs[0].invert_yaxis();axs[0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'synthetic_speedup.pdf');fig.savefig(r/'synthetic_speedup.png',dpi=160);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(6.75,2.8),sharey=True)
for ax,key,title in zip(axs,['layout_speedup','canonical_core_vs_materialized'],['Outgoing: materialized / fused','Core: materialized / canonical']):
 for j,t in enumerate([16,64]):
  vals=[x for x in native if x['threads']==t];ax.plot([x[key] for x in vals],[i+(-.1 if j==0 else .1) for i in range(7)],'o',color=colors[j],label=f'{t} workers')
 ax.axvline(1,color='gray',lw=.8);ax.set_title(title,fontsize=9);ax.set_xlabel('Latency ratio')
axs[0].set_yticks(range(7),[labels[x['case']['name']] for x in native[:7]]);axs[0].invert_yaxis();axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'ablation.pdf');plt.close(fig)
scaling=[summarize('native',t,2 if t in [16,64] else 0,False) for t in [1,4,16,32,64]]
(r/'scaling_summary.json').write_text(json.dumps({'complete':True,'rows':scaling,'scope':'One pinned trained 1024-token image trace, 3 processes/ISA, fixed candidate and best tested controls; added resource characterization after primary policy freeze'},indent=2)+'\n')
fig,axs=plt.subplots(1,2,figsize=(6.75,3.0))
for ax,which,title in zip(axs,['update','core'],['Outgoing C64','Complete core policy']):
 ts=[x['threads'] for x in scaling];cpu=[x[which+'_cpu_ms'] for x in scaling];amx=[x[which+'_ms'] for x in scaling];ax.plot(ts,cpu,'o-',label='Best CPU');ax.plot(ts,amx,'s-',label='AMX');ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(ts,list(map(str,ts)));ax.set_xlabel('Workers');ax.set_ylabel('Latency (ms)');ax.set_title(title);ax.grid(alpha=.2)
axs[0].legend();fig.tight_layout();fig.savefig(out/'resource_scaling.pdf');fig.savefig(r/'resource_scaling.png',dpi=160);plt.close(fig)
# Manuscript macros are generated from complete records, never hand-entered timings.
u=[x['update_speedup'] for x in native];c=[x['core_speedup'] for x in native];quality=native_data['rows'];history=load(r/'long_history.json');herr=[]
for row in history['rows']:
 for name in ['append_output','append_state','decode_state']:
  if name in row:herr.append(row[name]['normalized_rms'])
 for x in row.get('decode_output_checks',[]):herr.append(x['normalized_rms'])
 for x in row.get('checks',[]):herr.extend([x['state']['normalized_rms'],x['output']['normalized_rms']])
gemm=load(r/'gemm_throughput.json');macros={'NativeUpdateRange':f'{min(u):.2f}--{max(u):.2f}$\\times$','NativeCoreRange':f'{min(c):.2f}--{max(c):.2f}$\\times$','NativeUpdateGM':f'{gm(u):.3f}$\\times$','NativeCoreGM':f'{gm(c):.3f}$\\times$','NativeUpdatePass':str(sum(x>=1.3 for x in u)),'NativeRobustPass':str(sum(x['update_range'][0]>=1.3 for x in native)),'LayoutNativeGM':f"{gm([x['layout_speedup'] for x in native]):.3f}$\\times$",'NativeOutputError':f"{max(x['quality']['core_output']['normalized_rms'] for x in quality)*100:.3f}",'NativeStateError':f"{max(x['quality']['core_state']['normalized_rms'] for x in quality)*100:.3f}",'NativeProjectedError':f"{max(x['quality']['projected_attention_output']['normalized_rms'] for x in quality)*100:.3f}",'HistoryError':f'{max(herr)*100:.3f}','GemmPeak':f"{max(x['tflops'] for x in gemm['rows']):.1f}"}
for t in [16,64]:
 vals=[x['update_speedup'] for x in native if x['threads']==t];tag={16:'Sixteen',64:'SixtyFour'}[t];macros[f'Native{tag}GM']=f'{gm(vals):.3f}$\\times$';macros[f'Native{tag}Range']=f'{min(vals):.2f}--{max(vals):.2f}$\\times$'
(out/'macros.tex').write_text('\n'.join('\\newcommand{\\'+name+'}{'+value+'}' for name,value in macros.items())+'\n')
lines=['\\begin{table}[t]\\centering\\small','\\caption{Native outgoing stage, 16 workers. CPU time is the best tested control, including ISA-disabled BF16. Times in ms; speedups summarize process ratios.}\\label{tab:native}','\\begin{tabular}{lrrrr}\\toprule Workload & T & CPU & AMX & Ratio\\\\\\midrule']
for x in native[:7]:lines.append(f"{labels[x['case']['name']].replace(' / 1 stream','')} & {sum(x['case']['lengths'])} & {x['update_cpu_ms']:.3f} & {x['update_ms']:.3f} & {x['update_speedup']:.2f}$\\times$\\\\")
lines+=['\\bottomrule\\end{tabular}\\end{table}'];(out/'native_table.tex').write_text('\n'.join(lines)+'\n')
full=[];md=['# Controlled AMX KDA results','','CPU denominator includes ISA-disabled BF16 and tuned CPU controls. Three process ratios; ranges are observed process ranges, not confidence intervals.','']
for name,rows in [('Native image subgraphs',native),('Synthetic matrix',synthetic)]:
 full+=['\\subsection{'+name+'}','\\begin{center}\\small\\begin{tabular}{lrrrrrr}\\toprule','Case / workers & CPU stage ms & AMX stage ms & Stage ratio & Range & Core ratio & Core range\\\\\\midrule'];md+=['## '+name,'','| Case / workers | CPU stage ms | AMX ms | Stage ratio | Range | Core ratio | Core range |','|---|---:|---:|---:|---|---:|---|']
 for x in rows:
  text=(labels[x['case']['name']] if name.startswith('Native') else label(x['case']))+f" / {x['threads']}";ur=x['update_range'];cr=x['core_range'];full.append(f"{text} & {x['update_cpu_ms']:.3f} & {x['update_ms']:.3f} & {x['update_speedup']:.3f} & {ur[0]:.3f}--{ur[1]:.3f} & {x['core_speedup']:.3f} & {cr[0]:.3f}--{cr[1]:.3f}\\\\");md.append(f"| {text} | {x['update_cpu_ms']:.3f} | {x['update_ms']:.3f} | {x['update_speedup']:.3f} | {ur[0]:.3f}–{ur[1]:.3f} | {x['core_speedup']:.3f} | {cr[0]:.3f}–{cr[1]:.3f} |")
 full+=['\\bottomrule\\end{tabular}\\end{center}'];md+=['']
(out/'full_tables.tex').write_text('\n'.join(full)+'\n');(r/'results.md').write_text('\n'.join(md)+'\n');(r/'metrics.json').write_text(json.dumps({'complete':True,'macros':macros,'synthetic_stage_pass':sum(x['update_speedup']>=1.3 for x in synthetic),'synthetic_stage_robust':sum(x['update_range'][0]>=1.3 for x in synthetic),'native_stage_gm':gm(u),'native_core_gm':gm(c),'max_native_errors':{k:v for k,v in macros.items() if 'Error' in k}},indent=2)+'\n');print(json.dumps(macros,indent=2))
