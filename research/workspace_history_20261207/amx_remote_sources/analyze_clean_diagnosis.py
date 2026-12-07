"""Evidence-based stage attribution, same-path null controls and interventions."""
from pathlib import Path
import csv,datetime,hashlib,json,math,statistics
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/model'
def median(x):return statistics.median(x)
def gm(x):return math.exp(statistics.mean(math.log(z) for z in x))
def read(n):
 p=O/n
 return json.loads(p.read_text()) if p.exists() else {}
model=read('model_campaign_status.json');phasepath=O/'model_forward_profile.jsonl';profiles=[]
if phasepath.exists():
 for line in phasepath.read_text().splitlines():
  try:profiles.append(json.loads(line))
  except json.JSONDecodeError:pass
bymeasurement={}
for p in profiles:bymeasurement.setdefault(p['measurement'],[]).append(p)
modelrows=[];phasepairs=[]
keys=['model_forward_ns','kda_prepare_ns','kda_core_ns','kda_attention_ns','moe_ns','decoder_layers_ns','model_body_ns']
for case in sorted(set(r['case'] for r in model.get('rows',[]))):
 for rep in range(5):
  records={r['label']:r for r in model['rows'] if r['case']==case and r['rep']==rep}
  if set(records)!= {'baseline_A','baseline_B','optimized'}:continue
  aa,bb,oo=[records[x] for x in ['baseline_A','baseline_B','optimized']]
  same=aa['output_sha256']==bb['output_sha256']==oo['output_sha256'];assert same, (case,rep,'output mismatch')
  row=dict(case=case,rep=rep,same_output=same)
  for key in ['ttft_ms','tpot_ms','e2e_ms']:
   row[key]=dict(baseline_A=aa[key],baseline_B=bb[key],candidate=oo[key],AA_ratio=aa[key]/bb[key],AB_ratio=(aa[key]+bb[key])/2/oo[key])
  modelrows.append(row)
  for stage in ['prefill','decode']:
   def stagevalues(z):
    return [v for v in bymeasurement.get(z['measurement'],[]) if (v['tokens']>1)==(stage=='prefill')]
   parts={n:stagevalues(records[n]) for n in records}
   if not all(parts.values()):continue
   assert len({len(v) for v in parts.values()})==1
   sums={name:{k:sum(v.get(k,0) for v in x)/1e6 for k in keys} for name,x in parts.items()}
   for name,x in sums.items():
    x['non_core_model_ms']=x['model_forward_ns']-x['kda_core_ns']
    x['non_kda_attention_ms']=x['kda_attention_ns']-x['kda_core_ns']-x['kda_prepare_ns']
    x['other_model_ms']=x['model_forward_ns']-x['kda_attention_ns']-x['moe_ns']
   pairs={k:dict(baseline_A=sums['baseline_A'][k],baseline_B=sums['baseline_B'][k],candidate=sums['optimized'][k],AA_ratio=sums['baseline_A'][k]/sums['baseline_B'][k] if sums['baseline_B'][k] else None,AB_ratio=(sums['baseline_A'][k]+sums['baseline_B'][k])/2/sums['optimized'][k] if sums['optimized'][k] else None,delta_candidate_ms=sums['optimized'][k]-(sums['baseline_A'][k]+sums['baseline_B'][k])/2) for k in sums['optimized']}
   basecore=(sums['baseline_A']['kda_core_ns']+sums['baseline_B']['kda_core_ns'])/2
   basetotal=(sums['baseline_A']['model_forward_ns']+sums['baseline_B']['model_forward_ns'])/2
   phasepairs.append(dict(case=case,rep=rep,stage=stage,forward_calls=len(parts['optimized']),baseline_core_share=basecore/basetotal,components=pairs))
null=[]
for case in sorted(set(r['case'] for r in modelrows)):
 xs=[r for r in modelrows if r['case']==case]
 null.append(dict(case=case,rounds=len(xs),metrics={k:dict(AA_ratios=[r[k]['AA_ratio'] for r in xs],AB_ratios=[r[k]['AB_ratio'] for r in xs],median_AA=median(r[k]['AA_ratio'] for r in xs),median_AB=median(r[k]['AB_ratio'] for r in xs)) for k in ['ttft_ms','tpot_ms','e2e_ms']},all_outputs_equal=all(r['same_output'] for r in xs)))
coregroups={};phasegroups={};receipts=[];usagegroups=[]
KO=R/'reports/kda_system/clean_diagnosis_20261109/kernel'
plan=json.loads((KO/'kernel_plan.json').read_text());ph=hashlib.sha256((KO/'kernel_plan.json').read_bytes()).hexdigest()
for path in KO.glob('kernel_c*_r*.json'):
 d=json.loads(path.read_text())
 if not d.get('complete') or d['plan_sha256']!=ph:continue
 receipts.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 for row in d['rows']:
  usagegroups.append(dict(cores=d['cores'],wait=d['wait'],rep=d['rep'],case=row['case'],tasks=row.get('tasks'),cpu_environment_before=d.get('cpu_environment_before'),cpu_environment_after=d.get('cpu_environment_after'),variants={n:dict(wall_ms=z['median_ms'],cpu_ms=median(u['cpu_ms'] for u in z['usage']),voluntary_switches=median(u['voluntary'] for u in z['usage']),involuntary_switches=median(u['involuntary'] for u in z['usage']),cpu_over_wall=median(u['cpu_ms']/t for u,t in zip(z['usage'],z['windows_ms']))) for n,z in row['variants'].items()}))
  if row['case']=='dispatch_only':
   key=(d['cores'],d['wait'],'dispatch'+str(row['tasks']))
  else:key=(d['cores'],d['wait'],row['case'])
  coregroups.setdefault(key,[]).append(dict(rep=d['rep'],variants={n:z['median_ms'] for n,z in row['variants'].items()}))
  if row['case']!='dispatch_only' and row.get('profiles'):
   for flags,ps in row['profiles'].items():
    phasegroups.setdefault((*key,int(flags)),[]).append(dict(rep=d['rep'],caller_ms=median(p['caller'][0] for p in ps)/1e6,active_callbacks=median(p['active_callbacks'] for p in ps),critical_ms=median(p['critical_callback'][0] for p in ps)/1e6,critical_phase_ms=[median(p['critical_callback'][col] for p in ps)/1e6 for col in range(2,10)],outside_critical_callback_ms=median(p['caller'][0]-p['critical_callback'][0] for p in ps)/1e6))
kernel=[]
for (cores,wait,case),xs in sorted(coregroups.items()):
 variants={n:[dict(rep=x['rep'],latency_ms=x['variants'][n]) for x in xs] for n in xs[0]['variants']}
 contrasts={}
 if not case.startswith('dispatch'):
  for name,lhs,rhs in [('original_AA','original_base_A','original_base_B'),('original_AB','original_base_A','original_opt'),('same_source_combined','source_flags0','source_flags7'),('incoming_only','source_flags0','source_flags1'),('delta_only','source_flags0','source_flags2'),('paired_only','source_flags0','source_flags4'),('instrumentation_base','source_flags0','profile_flags0'),('instrumentation_opt','source_flags7','profile_flags7')]:
   ratios=[x['variants'][lhs]/x['variants'][rhs] for x in xs];contrasts[name]=dict(median_ratio=median(ratios),range=[min(ratios),max(ratios)],ratios=ratios)
 else:
  for name,lhs,rhs in [('remove_full_scratch','g0_s1','g0_s0'),('replace_full_with_lean','g0_s1','g0_s2'),('reuse_full_scratch','g0_s1','g0_s3'),('serial_no_scratch','g0_s0','g256_s0')]:
   ratios=[x['variants'][lhs]/x['variants'][rhs] for x in xs];contrasts[name]=dict(median_ratio=median(ratios),range=[min(ratios),max(ratios)],ratios=ratios)
 kernel.append(dict(cores=cores,wait=wait,case=case,processes=len(xs),variants=variants,contrasts=contrasts))
phases=[dict(cores=k[0],wait=k[1],case=k[2],flags=k[3],replicates=v) for k,v in sorted(phasegroups.items())]
waitcomparisons=[]
for c in [32,48,64,80,96]:
 for case in sorted(set(k['case'] for k in kernel)):
  group={k['wait']:k for k in kernel if k['cores']==c and k['case']==case}
  if len(group)!=2:continue
  names=['g0_s0','g0_s1','g256_s0'] if case.startswith('dispatch') else ['original_base_A','original_opt']
  waitcomparisons.append(dict(cores=c,case=case,ratios={n:median(z['latency_ms'] for z in group['default']['variants'][n])/median(z['latency_ms'] for z in group['PASSIVE']['variants'][n]) for n in names},processes={w:g['processes'] for w,g in group.items()}))
observer=[]
for rep in range(5):
 xs={r['profile_enabled']:r for r in model.get('profile_overhead_rows',[]) if r['rep']==rep}
 if set(xs)!={False,True}:continue
 observer.append(dict(rep=rep,same_output=xs[False]['output_sha256']==xs[True]['output_sha256'],metrics={k:dict(off_ms=xs[False][k],on_ms=xs[True][k],on_minus_off_ms=xs[True][k]-xs[False][k],off_over_on=xs[False][k]/xs[True][k]) for k in ['ttft_ms','tpot_ms','e2e_ms']}))
profile_validation=[]
for r in model.get('rows',[]):
 ps=bymeasurement.get(r['measurement'],[])
 mode_counts={}
 for x in ps:mode_counts[x['mode']]=mode_counts.get(x['mode'],0)+1
 profile_validation.append(dict(measurement=r['measurement'],forward_calls=len(ps),mode_counts=mode_counts,kda_calls_per_forward=sorted(set(x['kda_calls'] for x in ps)),heads=sorted(set(z[1] for x in ps for z in x['kda_shapes'])),pool_sequences=sorted(set(z[2] for x in ps for z in x['kda_shapes'])),reported_prompt_tokens=r['meta']['prompt_tokens'],reported_output_tokens=r['meta']['completion_tokens'],profile_tokens_sum=sum(x['tokens'] for x in ps)))
summary=dict(kernel_resource_usage=usagegroups,model_profile_observer_controls=observer,model_profile_validation=profile_validation,kernel_directory=str(KO),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model_complete=model.get('complete',False),model_request_cells=len(model.get('rows',[])),model_null_and_effect=null,model_pairs=modelrows,model_phase_pairs=phasepairs,kernel_processes=len(receipts),kernel_expected=30,kernel_contrasts=kernel,kernel_phase_profiles=phases,wait_policy_comparisons=waitcomparisons,kernel_receipts=receipts,scope='Causal contrasts with matched clocks/geometry/ownership. No cache-miss or hardware-bandwidth attribution from timing alone. Model crossover is one loaded model process;5 temporal rounds are not5 fresh servers; both overlapping project standby services paused. Original measured full-model regression is retained separately.')
(O/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
with (O/'model_stage_contrasts.csv').open('w') as f:
 fields=['case','rep','stage','forward_calls','component','baseline_A_ms','baseline_B_ms','candidate_ms','AA_ratio','AB_ratio','delta_candidate_ms'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for row in phasepairs:
  for component,z in row['components'].items():w.writerow(dict(case=row['case'],rep=row['rep'],stage=row['stage'],forward_calls=row['forward_calls'],component=component,baseline_A_ms=z['baseline_A'],baseline_B_ms=z['baseline_B'],candidate_ms=z['candidate'],AA_ratio=z['AA_ratio'],AB_ratio=z['AB_ratio'],delta_candidate_ms=z['delta_candidate_ms']))
text=['# Causal timing diagnosis','',f"Updated {summary['updated_utc']}; model{summary['model_request_cells']}/45 requests, complete={summary['model_complete']}; kernel{len(receipts)}/30 processes.",'','## Experimental logic','','1. Localize full-model regression at prefill/decode and KDA versus the rest of the same forward.','2. Same-loaded-model baseline_A and baseline_B select the identical kernel. Their A/A spread tests whether effects can be distinguished from temporal/order variability. Optimized requests change only the old KDA kernel selection.','3. Same-source flags0/1/2/4/7 isolate incoming packing, delta packing, paired scan and combination, with exact output/state validation.','4. Dispatch-only probes isolate scratch setup/destruction and parallel entry. Default/PASSIVE environments test runtime wait policy; they are not cache counters.','5. Instrumented/uninstrumented timing contrasts check observer cost. Profile residual includes dispatch, staggered callback starts, join and destruction; it is not exclusively synchronization.','','## Same-model HTTP crossover','','|Case|Rounds|TTFT A/B median|TPOT A/B median|E2E A/B median|E2E A/A ratios|','|---|---:|---:|---:|---:|---|']
for z in null:text.append(f"|{z['case']}|{z['rounds']}|{z['metrics']['ttft_ms']['median_AB']:.3f}|{z['metrics']['tpot_ms']['median_AB']:.3f}|{z['metrics']['e2e_ms']['median_AB']:.3f}|{', '.join(f'{x:.3f}' for x in z['metrics']['e2e_ms']['AA_ratios'])}|")
text+=['','## Full-forward phase contrasts','','Each measured forward contains mutually exclusive coarse partitions KDA core, preparation, remaining KDA attention, MoE and remaining model work. Nested model/body/layer totals are validation boundaries and are not added. Raw per-forward profiles and per-stage paired millisecond deltas are preserved. For each component, a regression causal claim requires a repeatable A/B delta exceeding same-path variability.','','## Kernel and runtime contrasts','','|Cores|Wait|Case|Processes|Original A/B|Original A/A range|Same-source combined|','|---:|---|---|---:|---:|---|---:|']
for z in kernel:
 if z['case'].startswith('dispatch'):continue
 cs=z['contrasts'];text.append(f"|{z['cores']}|{z['wait']}|{z['case']}|{z['processes']}|{cs['original_AB']['median_ratio']:.3f}|{cs['original_AA']['range'][0]:.3f}--{cs['original_AA']['range'][1]:.3f}|{cs['same_source_combined']['median_ratio']:.3f}|")
text+=['','## Instrumentation controls','','Model profile-on/off is three paired requests in the same server. Ratios below are off/on; they include temporal variation and cannot isolate the small clock cost precisely.','','|Round|TTFT off/on|TPOT off/on|E2E off/on|Same output|','|---:|---:|---:|---:|---|']
for z in observer:text.append(f"|{z['rep']}|{z['metrics']['ttft_ms']['off_over_on']:.3f}|{z['metrics']['tpot_ms']['off_over_on']:.3f}|{z['metrics']['e2e_ms']['off_over_on']:.3f}|{z['same_output']}|")
text+=['','The failed original kernel campaign stopped before its first measured worker because an unset default wait-policy field was indexed during receipt logging. The separate v2 helper repaired receipt logging, then its first worker exposed missing scalar-only dispatch registration after five measured core cases. Both failed campaigns and their partial receipts remain untouched and excluded. The accepted v3 campaign repairs the dispatch registration, exercises all dispatch controls on/off in preflight, and records process CPU time and cgroup quota statistics; original kernel math, binaries and CPU binding remain unchanged.','','Raw latency, all control ratios, phase vectors and wait-policy comparisons are in analysis.json. Model millisecond contrasts are exported to model_stage_contrasts.csv. Failed/partial receipts and source/binary hashes are retained. Completed source-copy validation establishes exact equivalence on every tested geometry, not end-to-end answer-quality equivalence.']
(O/'REPORT.md').write_text('\n'.join(text)+'\n');print('CAUSAL ANALYSIS',len(model.get('rows',[])),'model requests',len(receipts),'kernel processes',flush=True)
