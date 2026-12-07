"""Audit completed campaigns; export every absolute latency and measured event."""
from pathlib import Path
import csv,hashlib,json,math,statistics,sys
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation';assert Path('/.dockerenv').exists()
from servegen_scope import SCOPE,SCOPE_SHA256,case_ids,receipt_complete
plan=json.loads((OUT/'plan.json').read_text());plan_sha=hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest()
def records(pattern):
 result=[]
 for p in sorted(OUT.glob(pattern)):
  try:j=json.loads(p.read_text())
  except json.JSONDecodeError:continue
  if j.get('complete'):result.append((p,j))
 return result
def write_csv(name,rows):
 if not rows:return
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
kernels=records('kernel_c*_r*.json');ordinary=[(p,j) for p,j in kernels if not p.stem.endswith('_grid')];grids=[(p,j) for p,j in kernels if p.stem.endswith('_grid')];layers=records('layer_c*_r*.json');services=records('prefill_service_r*.json')
raw=[];cells={};audits=[]
for p,j in ordinary+grids:
 assert j['plan_sha256']==plan_sha and j['ld_preload']==''
 assert len(set(j['affinity']['worker_cpus']))==j['cores'] and all(x==1 for x in j['affinity']['worker_affinity_counts'])
 for r in j['rows']:
  for name,z in r['variants'].items():
   for window,ms in enumerate(z['windows_ms']):raw.append(dict(file=p.name,cores=j['cores'],rep=j['rep'],case=r['case_id'],family=r['family'],heads=r['heads'],batch=r['batch'],lengths=json.dumps(r['lengths']),variant=name,window=window,calls=r['calls_per_window'],latency_ms=ms,window_total_ms=r['window_total_ms'][name][window]))
  if not p.stem.endswith('_grid'):cells.setdefault((j['cores'],r['case_id']),[]).append((j['rep'],r))
 audits.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(j['rows']),complete=True))
write_csv('kernel_raw_latency.csv',raw)
aggregates=[]
for (c,name),recs in sorted(cells.items()):
 r=recs[0][1]
 for variant in r['variants']:
  med=[rec['variants'][variant]['median_ms'] for _,rec in recs];aggregates.append(dict(cores=c,case=name,family=r['family'],heads=r['heads'],batch=r['batch'],variant=variant,processes=len(recs),latency_ms=statistics.median(med),process_min_ms=min(med),process_max_ms=max(med),status='confirmed' if len(recs)==3 else 'diagnostic',total_tokens=sum(r['lengths'])))
write_csv('kernel_absolute_latency.csv',aggregates)
gridrows=[]
for p,j in grids:
 for r in j['rows']:
  controls={k:z['median_ms'] for k,z in r['variants'].items() if k.startswith('lean_')};winner=min(controls,key=controls.get);gridrows.append(dict(cores=j['cores'],rep=j['rep'],case=r['case_id'],best_tested_lean=winner,best_tested_lean_ms=controls[winner],fixed_paired_ms=r['variants']['out_paired64']['median_ms'],frozen_model_ms=r['variants']['out_model']['median_ms'],speedup_fixed_vs_grid=controls[winner]/r['variants']['out_paired64']['median_ms'],speedup_model_vs_grid=controls[winner]/r['variants']['out_model']['median_ms']))
write_csv('strong_grid_controls.csv',gridrows)
layerraw=[];layercells={}
for p,j in layers:
 assert j['ld_preload']=='' if 'ld_preload' in j else True
 for r in j['rows']:
  layercells.setdefault((j['cores'],r['name']),[]).append((j['rep'],r))
  for v,z in r['variants'].items():
   for w,ms in enumerate(z['windows_ms']):layerraw.append(dict(file=p.name,cores=j['cores'],rep=j['rep'],case=r['name'],batch=r['batch'],lengths=json.dumps(r['lengths']),variant=v,window=w,latency_ms=ms,prepare_ms=r['phases_ms'][v][w]['qkv_conv_gate_ms'],kda_ms=r['phases_ms'][v][w]['kda_core_ms'],finish_ms=r['phases_ms'][v][w]['norm_projection_residual_mlp_ms']))
write_csv('layer_raw_latency.csv',layerraw)
events=[];service_summary=[]
def quantile(values,q):
 vals=sorted(values);pos=(len(vals)-1)*q;lo=int(pos);hi=min(lo+1,len(vals)-1);return vals[lo]+(pos-lo)*(vals[hi]-vals[lo])
for p,j in services:
 for r in j['rows']:
  for e in r['events']:events.append(dict(rep=j['rep'],variant=r['variant'],batch_cap=r['batch_cap'],load_multiplier=r['load_multiplier'],offered_qps=r['offered_qps'],**e))
  z=dict(rep=j['rep'],variant=r['variant'],batch_cap=r['batch_cap'],load_multiplier=r['load_multiplier'],offered_qps=r['offered_qps'],completed_qps=r['completed_qps'],requests=r['completed'],dropped=r['dropped'],mean_actual_batch=statistics.mean(b['actual_batch'] for b in r['batches']))
  for metric in ['queue_ms','prefill_response_ms','scheduled_response_ms','release_jitter_ms']:
   for label,q in [('p50',.5),('p95',.95),('p99',.99)]:z[metric+'_'+label]=quantile([e[metric] for e in r['events']],q)
  service_summary.append(z)
write_csv('prefill_service_events.csv',events);write_csv('prefill_service_latency.csv',service_summary)
# Optimization ratios are paired within each fresh-process repetition.
def paired(rows,base,opt):
 by_rep={rep:r for rep,r in rows}
 assert len(by_rep)==len(rows),'Duplicate repetitions must be adjudicated'
 ratios=[by_rep[rep]['variants'][base]['median_ms']/by_rep[rep]['variants'][opt]['median_ms'] for rep in sorted(by_rep)]
 return dict(processes=len(ratios),speedup=statistics.median(ratios),process_min=min(ratios),process_max=max(ratios),status='confirmed' if set(by_rep)=={0,1,2} else 'diagnostic')
relative=[]
for (cores,name),recs in sorted(cells.items()):
 if name not in case_ids('kernel'):continue
 for base,opt,boundary in [('core_baseline','core_optimized','complete_core'),('out_lean64','out_paired64','fixed_outgoing'),('out_matched_lean','out_model','matched_model_outgoing')]:
  relative.append(dict(cores=cores,case=name,boundary=boundary,baseline=base,optimized=opt,total_tokens=sum(recs[0][1]['lengths']),batch=recs[0][1]['batch'],heads=recs[0][1]['heads'],**paired(recs,base,opt)))
write_csv('kernel_relative_speedup.csv',relative)
layerrelative=[]
for (cores,name),recs in sorted(layercells.items()):
 if name not in case_ids('layer'):continue
 layerrelative.append(dict(cores=cores,case=name,boundary='trained_layer',baseline='baseline',optimized='optimized',total_tokens=sum(recs[0][1]['lengths']),batch=recs[0][1]['batch'],**paired(recs,'baseline','optimized')))
write_csv('layer_relative_speedup.csv',layerrelative)
gridrelative=[]
for cores in SCOPE['cores']:
 for name in case_ids('grid'):
  selected=[r for r in gridrows if r['cores']==cores and r['case']==name]
  if not selected:continue
  reps={r['rep'] for r in selected};assert len(reps)==len(selected)
  for key,label in [('speedup_fixed_vs_grid','fixed_paired'),('speedup_model_vs_grid','frozen_model')]:
   vals=[r[key] for r in selected]
   gridrelative.append(dict(cores=cores,case=name,optimized=label,baseline='best_tested_16_lean',processes=len(reps),speedup=statistics.median(vals),process_min=min(vals),process_max=max(vals),status='confirmed' if reps=={0,1,2} else 'diagnostic'))
write_csv('grid_relative_speedup.csv',gridrelative)
coverage={};missing={}
for stage in ['kernel','grid','layer']:
 valid=[];absent=[]
 for cores in SCOPE['cores']:
  for rep in SCOPE['reps']:
   path=OUT/(f'kernel_c{cores}_r{rep}_grid.json' if stage=='grid' else f'{stage}_c{cores}_r{rep}.json')
   (valid if receipt_complete(path,stage,cores,rep) else absent).append(path.name)
 coverage[stage]=dict(complete=not absent,verified_processes=len(valid),expected_processes=15,required_cases=len(case_ids(stage)),expected_case_process_pairs=15*len(case_ids(stage)))
 missing[stage]=absent
for p,j in layers:audits.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rows=len(j['rows']),complete=True))
counts=dict(kernel_processes=len(ordinary),archived_kernel_shapes=sum(len(j['rows']) for _,j in ordinary),confirmed_selected_kernel_cells=sum(r['status']=='confirmed' and r['boundary']=='complete_core' for r in relative),expected_kernel_cells=5*len(case_ids('kernel')),grid_processes=len(grids),expected_grid_cells=5*len(case_ids('grid')),layer_processes=len(layers),confirmed_selected_layer_cells=sum(r['status']=='confirmed' for r in layerrelative),expected_layer_cells=5*len(case_ids('layer')),service_processes=len(services),service_requests=len(events),kernel_windows=len(raw),layer_windows=len(layerraw))
a3b_path=OUT/'a3b/summary.json';a3b=json.loads(a3b_path.read_text()) if a3b_path.exists() else {'complete':False,'counts':{}}
counts['a3b_processes']=a3b['counts'];counts['prototype_required']=False
k3_complete=all(z['complete'] for z in coverage.values());complete=k3_complete and a3b['complete']
summary=dict(complete=complete,k3_complete=k3_complete,a3b_complete=a3b['complete'],counts=counts,coverage=coverage,missing_receipts=missing,audit=audits,plan_sha256=plan_sha,compact_scope_sha256=SCOPE_SHA256,a3b_summary_sha256=hashlib.sha256(a3b_path.read_bytes()).hexdigest() if a3b_path.exists() else None,boundaries=plan['boundaries'],scope='Structural subset, not timing-selected. Historical superset receipts retained and audited; only selected cases enter compact plots.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
# Plot only confirmed paired cells. Each panel declares its own denominator.
try:
 sys.path.insert(0,str(ROOT/'.cache/research_py'))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':7.1,'axes.labelsize':7.1,'axes.titlesize':7.3,'legend.fontsize':6.1,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 blue='#28668c';orange='#c77738'
 def decorate(ax):
  ax.axhline(1,color='#858585',linewidth=.6,linestyle='--');ax.grid(axis='y',alpha=.16);ax.set_axisbelow(True);ax.set_ylabel('Baseline / optimized time')
 def draw(ax,names,boundary,labels):
  found=False
  for color,style,label in [(blue,'complete_core','Earlier core'),(blue,'fixed_outgoing','Fixed lean')]:
   if boundary is not None and style!=boundary:continue
   points=[next((z for z in relative if z['cores']==64 and z['case']==name and z['boundary']==style and z['status']=='confirmed'),None) for name in names]
   points=[(i,z) for i,z in enumerate(points) if z is not None]
   if not points:continue
   found=True;ax.errorbar([i for i,z in points],[z['speedup'] for i,z in points],yerr=[[z['speedup']-z['process_min'] for i,z in points],[z['process_max']-z['speedup'] for i,z in points]],color=color,marker='o',markersize=3,linewidth=.9,elinewidth=.5,capsize=1,label=label)
  ax.set_xticks(range(len(names)),labels);decorate(ax)
  if found:ax.legend(frameon=False)
  return found
 if any(z['cores']==64 and z['status']=='confirmed' for z in relative):
  fig,axes=plt.subplots(1,3,figsize=(7.0,1.85))
  draw(axes[0],['same_length_L512','same_length_L2048','same_length_L8192'],'fixed_outgoing',['512','2048','8192']);axes[0].set_title('(a) Single-stream length');axes[0].set_xlabel('Tokens processed in this call')
  draw(axes[1],[f'fixed_total4096_B{B}' for B in [1,2,4,8]],'fixed_outgoing',['1','2','4','8']);axes[1].set_title('(b) Fixed aggregate work');axes[1].set_xlabel('Requests; 4096 total tokens')
  draw(axes[2],['mixed_p90_H24','mixed_p90_H48','mixed_p90'],'fixed_outgoing',['24','48','96']);axes[2].set_title('(c) Local head geometry');axes[2].set_xlabel('Heads; same stream length')
  fig.tight_layout(pad=.35,w_pad=.6);fig.savefig(OUT/'compact_servegen_kernel.pdf',bbox_inches='tight',pad_inches=.025);fig.savefig(OUT/'compact_servegen_kernel.png',bbox_inches='tight',pad_inches=.025,dpi=180);plt.close(fig)
 if any(z['status']=='confirmed' for z in gridrelative):
  fig,axes=plt.subplots(1,2,figsize=(7.0,1.85))
  for ax,(name,label) in zip(axes,[('mixed_p99','Long reconstructed stream'),('fixed_total4096_B8','Eight independent streams')]):
   for variant,color,legend in [('fixed_paired',orange,'Fixed C64/V128'),('frozen_model',blue,'Frozen model')]:
    points=sorted([z for z in gridrelative if z['case']==name and z['optimized']==variant and z['status']=='confirmed'],key=lambda z:z['cores'])
    ax.errorbar([z['cores'] for z in points],[z['speedup'] for z in points],yerr=[[z['speedup']-z['process_min'] for z in points],[z['process_max']-z['speedup'] for z in points]],color=color,marker='o',markersize=3,linewidth=.9,elinewidth=.5,capsize=1,label=legend)
   ax.set_xticks(SCOPE['cores']);ax.set_title(label);ax.set_xlabel('Physical cores');decorate(ax);ax.set_ylabel('Best tested lean / optimized time');ax.legend(frameon=False)
  fig.tight_layout(pad=.35);fig.savefig(OUT/'compact_servegen_grid.pdf',bbox_inches='tight',pad_inches=.025);fig.savefig(OUT/'compact_servegen_grid.png',bbox_inches='tight',pad_inches=.025,dpi=180);plt.close(fig)
except ImportError:pass
lines=['# Compact ServeGen evaluation','',f'Complete: **{complete}**; native K3 matrix: **{k3_complete}**; full A3B matrix: **{a3b["complete"]}**.','',
'## Experimental questions','',
'1. Does the kernel transfer across current-call lengths? Three same-activation lengths512/2048/8192 plus three reconstructed sequence geometries.','2. Does independent state/task supply change the benefit? Fixed4096 total tokens split across1/2/4/8 requests, and heterogeneous B4/B8.','3. Does local model/hardware geometry change the benefit? H24/48/96 and balanced32/48/64/80/96 cores.','4. Does the frozen policy beat a fully tuned conventional producer? All16 C/value-row lean configurations on four structural cases, with every core budget and three processes.','5. How much survives integration? Four native K3 trained-layer inputs and complete A3B SGLang serving.','',
'Optimization is reported as paired baseline/optimized elapsed-time ratios; below1 is a regression. Each comparison declares its timing boundary and baseline. Raw milliseconds prove execution scale and remain fully exported rather than repeated in the PDF. Three-process paired medians and observed process ranges are not confidence intervals.','',
'`compact_scope.json` supersedes only the execution subset of the unchanged original `plan.json`. It was specified structurally at the user\'s request, without selecting favorable timings. Existing superset receipts remain usable; completion checks every selected case and every core/rep, not merely the number of files. Historical extra rows stay in raw CSVs but do not enter compact figures. The primary completed trained/stress study and later transfer tests remain distinct.','',
'## Files','',
'- `kernel_relative_speedup.csv`, `grid_relative_speedup.csv`, `layer_relative_speedup.csv`: confirmed paired ratios, retained regressions and diagnostic cells.','- `kernel_raw_latency.csv`, `kernel_absolute_latency.csv`, `strong_grid_controls.csv`, `layer_raw_latency.csv`: unchanged measurements, all windows and absolute milliseconds.','- `summary.json`: selected-case completion, missing receipts and source/scope hashes.','- `native_capture.json`, `native_validation.json`: trained image/text processing and numerical validation.','- `a3b/`: complete-model TEXT streaming/throughput, original21-case main campaign and fixed scaling/arrival protocol, output and launch receipts.','',
'## Source and inference boundaries','',
'ServeGen is production-derived distributions and fitted arrivals, not original prompts/pixels or a joint trace. Its source Qwen2.5-VL uses softmax rather than KDA. Source image/text labels describe provenance; KDA depends on token activations and state ownership. A3B geometry replay substitutes text for image budgets and is not VLM generation. Native K3 inputs use deterministic content and trained image processing; vision preprocessing is outside decoder-layer timing.16K/128K A3B inputs are controlled stress, not natural ServeGen long text. Full-model SLO and task quality are not established.','',
'## Reproduce','',
'Programs execute inside Docker with cleared LD_PRELOAD and checked balanced affinity. `servegen_pipeline.py` uses the shared lock, runs timing processes sequentially and resumes verified selected coverage. Three fresh processes per selected cell are required before publication of the supplementary results. Existing failures and raw records remain archived.']
(OUT/'README.md').write_text('\n'.join(lines)+'\n')
print('SERVEGEN COMPACT REPORT',json.dumps(dict(counts=counts,coverage=coverage)),flush=True)
if complete:
 import subprocess
 subprocess.run([sys.executable,str(ROOT/'research/kda_system/servegen_paper_build.py')],cwd=ROOT,check=True)
