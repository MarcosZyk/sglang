"""Four-arm v8 materialization/core transfer analysis with explicit boundaries."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,math,os,statistics
assert Path('/.dockerenv').exists()
ap=argparse.ArgumentParser();ap.add_argument('--audit',action='store_true');args=ap.parse_args()
R=Path('/workspace');D=R/os.environ.get('AMX_FLOW_MODEL_OUT','reports/kda_system/flow_model_v10_20261110')
P=json.loads((D/'plan.json').read_text());S=json.loads((D/'status.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def gm(v):return math.exp(statistics.mean(math.log(x) for x in v))
def export(name,rows):
 if not rows:return
 with (D/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
geometry={}
for file in D.glob('geometry_r*.jsonl'):
 for line in file.read_text().splitlines():
  x=json.loads(line);geometry.setdefault(x['measurement'],[]).append(x)
def signature(row,records):
 mapping={};out=[];trajectory=[]
 for ordinal,r in enumerate(records):
  assert len(r['kda_geometries'])==r['kda_calls']==20
  assert all(x==r['kda_geometries'][0] for x in r['kda_geometries'])
  cores=[]
  for T,H,N,active,lengths,slots in r['kda_geometries']:
   assert T==sum(lengths) and N==len(lengths)==len(slots)
   live=[slot for L,slot in zip(lengths,slots) if L>0 and slot>=0]
   assert len(live)==active and len(live)==len(set(live))
   cs=[]
   for slot in slots:
    if slot>=0:
     if slot not in mapping:mapping[slot]=len(mapping)
     cs.append(mapping[slot])
    else:cs.append(slot)
   cores.append([T,H,N,active,lengths,cs])
  trajectory.append(dict(forward=ordinal,raw_slots=r['kda_geometries'][0][5],canonical_slots=cores[0][5]))
  out.append([r.get(k) for k in ['mode','tokens','batch_size','seq_lens_cpu','extend_seq_lens_cpu','extend_prefix_lens_cpu']]+[cores])
 assert len(mapping)==row['offered_cohort_size']
 return out,dict(raw_to_canonical=mapping,forwards=trajectory)
def expected_variant(r,c):
 active=[L for L,slot in zip(c['lengths'],c['indices']) if L>0 and slot>=0]
 if r['label']!='flow' or not active:return 'reference'
 if r['torch_threads']==64 and c['heads']==32 and len(c['lengths'])==len(c['indices'])==1 and c['lengths'][0]==1 and c['indices'][0]>=0:return 'decode_caller8'
 if max(active)>16 and len(active)*c['heads']>r['torch_threads'] and max(active)>=2*min(active):return 'balanced'
 return 'reference'
latencies=['ttft_ms','e2e_ms','tpot_ms','cohort_elapsed_ms']
for phase in ('prefill','decode'):
 latencies += [phase+'_'+m+'_ms' for m in ('core','preparation','return_tail','wrapper','model')]
rates=['e2e_tokens_s','decode_model_tokens_s']
cells=[];groups={};raw=[];slots=[];raw_gate_receipts=[];contrasts=[];checks=[]
for row in S['rows']:
 assert row['runtime_valid'] and row['runtime_check']['complete'] and not row['profile_enabled']
 records=geometry[row['measurement']]
 assert all(r['mode'] in (1,2) and r['torch_threads']==64 for r in records)
 assert sum(r['tokens'] for r in records if r['mode']==1)==sum(q['input_tokens'] for q in row['requests'])
 assert sum(r['tokens'] for r in records if r['mode']==2)==sum(q['output_tokens']-1 for q in row['requests'])
 for forward,r in enumerate(records):
  assert len(r['kda_call_records'])==r['kda_calls']==20
  expected_counts={}
  for ordinal,c in enumerate(r['kda_call_records']):
   assert c['core_ordinal']==ordinal and c['numerical_check'] is None
   assert c['preparation_begin_ns']<=c['core_begin_ns']<=c['core_end_ns']<=c['wrapper_return_ns']
   assert c['core_ns']==c['core_end_ns']-c['core_begin_ns']
   assert c['preparation_ns']==c['core_begin_ns']-c['preparation_begin_ns']
   assert c['inter_core_gap_ns'] is None if ordinal==0 else c['inter_core_gap_ns']==c['preparation_begin_ns']-r['kda_call_records'][ordinal-1]['wrapper_return_ns']>=0
   assert c['actual_variant']==expected_variant(r,c)
   method='original' if row['label'] in ('fixed_A','fixed_B') else 'materialization'
   assert c['preparation_method']==method
   assert c['branch']['gate_branch']=='softplus' and c['branch']['A_log_present'] and c['branch']['lower_bound'] is None
   if method=='materialization':assert c['gate_ownership']['materialized'] and c['gate_ownership']['activated_gate_storage_distinct']
   assert c['raw_gate']['dtype'] in ('torch.bfloat16','torch.float32')
   key=f"{c['actual_variant']}:{c['tokens']}:{c['heads']}:{c['sequences']}"
   expected_counts[key]=expected_counts.get(key,0)+1
   raw_gate_receipts.append(dict(measurement=row['measurement'],forward=forward,core_ordinal=ordinal,phase='prefill' if r['mode']==1 else 'decode',**c['raw_gate'],**c['gate_ownership'],**c['branch']))
  assert expected_counts==r['executed_cores']
  assert sum(c['core_ns'] for c in r['kda_call_records'])==r['kda_core_ns']
  assert sum(c['preparation_ns'] for c in r['kda_call_records'])==r['kda_prepare_ns']
 cell=dict(case=row['case'],rep=row['rep'],label=row['label'],cohort_elapsed_ms=row['elapsed_ms'],output_ids={q['request']:q['output_ids'] for q in row['requests']})
 for m in ['ttft_ms','e2e_ms','tpot_ms']:cell[m]=statistics.median(q[m] for q in row['requests'])
 for phase,mode in [('prefill',1),('decode',2)]:
  gs=[r for r in records if r['mode']==mode];cs=[c for r in gs for c in r['kda_call_records']]
  core=sum(c['core_ns'] for c in cs)/1e6;prep=sum(c['preparation_ns'] for c in cs)/1e6
  tail=sum(c['wrapper_return_ns']-c['core_end_ns'] for c in cs)/1e6
  cell.update({phase+'_core_ms':core,phase+'_preparation_ms':prep,phase+'_return_tail_ms':tail,phase+'_wrapper_ms':core+prep+tail,phase+'_model_ms':sum(r['model_forward_ns'] for r in gs)/1e6})
 cell['e2e_tokens_s']=sum(q['output_tokens'] for q in row['requests'])*1000/row['elapsed_ms']
 cell['decode_model_tokens_s']=sum(q['output_tokens']-1 for q in row['requests'])*1000/cell['decode_model_ms']
 cell['geometry'],trajectory=signature(row,records);slots.append(dict(case=row['case'],rep=row['rep'],label=row['label'],**trajectory))
 cells.append(cell);group=groups.setdefault((row['case'],row['rep']),{});assert row['label'] not in group;group[row['label']]=cell
 for q in row['requests']:raw.append(dict(case=row['case'],rep=row['rep'],label=row['label'],**{k:q[k] for k in ['request','input_tokens','output_tokens','ttft_ms','e2e_ms','tpot_ms','output_sha256']}))
definitions=[('materialization_vs_baseline','baseline_midpoint','materialization'),('flow_vs_materialization','materialization','flow'),('flow_vs_baseline','baseline_midpoint','flow')]
for (case,rep),g in groups.items():
 if set(g)!=set(P['labels']):continue
 A=g['fixed_A'];B=g['fixed_B'];M=g['materialization'];F=g['flow']
 assert A['output_ids']==B['output_ids']==M['output_ids']==F['output_ids']
 assert A['geometry']==B['geometry']==M['geometry']==F['geometry']
 checks.append(dict(case=case,rep=rep,outputs_equal=True,execution_geometry_equal=True,all_four_arms=True))
 for metric in latencies+rates:
  midpoint=statistics.mean([A[metric],B[metric]])
  for name,base_label,candidate_label in definitions:
   base=midpoint if base_label=='baseline_midpoint' else g[base_label][metric]
   candidate=g[candidate_label][metric]
   ratio=base/candidate if metric in latencies else candidate/base
   contrasts.append(dict(case=case,rep=rep,comparison=name,metric=metric,baseline_label=base_label,candidate_label=candidate_label,baseline=base,candidate=candidate,improvement_ratio=ratio,reference_A=A[metric],reference_B=B[metric],reference_AA_abs=abs(A[metric]-B[metric]),unit='ms' if metric in latencies else 'tokens/s'))
expected_groups=len(P['cases'])*P['temporal_rounds']
full=len(cells)==P['expected_cohorts'] and len(checks)==expected_groups
results=[]
for case in P['cases']:
 for comparison,_,_ in definitions:
  metrics={}
  for metric in latencies+rates:
   rr=sorted((x for x in contrasts if x['case']==case['case_id'] and x['comparison']==comparison and x['metric']==metric),key=lambda x:x['rep'])
   if rr:metrics[metric]=dict(baseline=statistics.median(x['baseline'] for x in rr),candidate=statistics.median(x['candidate'] for x in rr),paired_GM=gm([x['improvement_ratio'] for x in rr]),ratios=[x['improvement_ratio'] for x in rr],AA_differences=[x['reference_AA_abs'] for x in rr],unit=rr[0]['unit'])
  results.append(dict(case=case['case_id'],comparison=comparison,metrics=metrics))
numerical=S.get('numerical_diagnostics',[])
analysis=dict(complete=full and S['complete'],main_measurements_complete=full,completed_cohorts=len(cells),expected_cohorts=P['expected_cohorts'],complete_groups=len(checks),expected_groups=expected_groups,model_loads=len(S['servers']),temporal_rounds=P['temporal_rounds'],main_runtime_checks=len(S['runtime_checks']),diagnostic_runtime_checks=len(S['diagnostic_runtime_checks']),numerical_diagnostics=len(numerical),comparison_definitions=definitions,results=results,output_checks=checks,source_plan_sha256=sha(D/'plan.json'),analysis_source_sha256=sha(Path(__file__)),scope=P['scope'])
write(D/'analysis.json',analysis);write(D/'slot_relabeling.json',slots);write(D/'raw_gate_receipts.json',raw_gate_receipts);export('requests.csv',raw);export('latency_contrasts.csv',contrasts)
report=['# Four-arm materialization and core transfer','',f"Main {len(cells)}/{P['expected_cohorts']} cohorts; complete four-arm groups {len(checks)}/{expected_groups}; numerical diagnostics {len(numerical)}/2. One model process, three temporal rounds.",'',
 'All arms share compatibility fixes, FP32 states and unchanged libraries. Reference A/A uses original safe-gate materialization. The materialization arm uses the reference core with owned-storage in-place safe-gate preparation. Flow uses the same preparation with model-confirmed B1 caller8 and balanced ragged prefill; B4 decode remains reference. Timed wrapper is preparation + core + post-inner return tail, distinct from the complete KDA attention module and complete model forward.','',
 '|Case|Comparison|Prefill preparation|Prefill wrapper|Prefill model|Decode core|Decode wrapper|Decode model|E2E|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for r in results:
 m=r['metrics']
 if not m:continue
 keys=['prefill_preparation_ms','prefill_wrapper_ms','prefill_model_ms','decode_core_ms','decode_wrapper_ms','decode_model_ms','e2e_ms']
 report.append('|'+r['case']+'|'+r['comparison']+'|'+'|'.join(f"{m[k]['paired_GM']:.4f}×" for k in keys)+'|')
report+=['','Ratios use paired A/A midpoint for baseline comparisons and the materialization arm for the core-only comparison. Raw latency totals, per-round ratios and reference A/A differences are retained in latency_contrasts.csv. Numerical diagnostics carry no timings and are excluded from the main results. Actual raw-gate dtype, shape, strides and owned-storage receipts are retained per ordered call.']
(D/'REPORT.md').write_text('\n'.join(report)+'\n')
if args.audit:
 from flow_model_v10_lock_guard import validate_external_guard
 held=validate_external_guard(D,P['hashes']['research/kda_system/flow_model_v10_lock_guard.py'])
 assert held['pid']==S['external_lock_guard']['pid']
 phases=[json.loads(x) for x in (D/'lock_guard/checks.jsonl').read_text().splitlines()]
 assert any(x['phase']=='after_service_restoration' and x['locked_verified'] for x in phases)
 assert S['warm_branch_gate_complete'] and json.loads((D/'WARM_BRANCH_GATE.json').read_text())['complete']
 assert full and S['complete'] and len(S['servers'])==1 and len(S['warmups'])==4
 assert len(S['runtime_checks'])==P['expected_cohorts']+4 and all(x['complete'] for x in S['runtime_checks'])
 assert len(raw)==P['expected_requests'] and S['main_measurements_complete']
 assert len(numerical)==len(S['diagnostic_runtime_checks'])==2
 assert all(x['runtime_valid'] and not x['timing_claims'] and x['outputs2_equal_to_main_prefix'] and x['canonical_geometry_prefix_equal'] for x in numerical)
 ns=[json.loads(x) for x in (D/'numerical_geometry.jsonl').read_text().splitlines()]
 assert len(ns)==5 and sum(x['kda_calls'] for x in ns)==100
 assert all(x['timing_claims'] is False and all(c['numerical_check']['complete'] for c in x['kda_call_records']) for x in ns)
 for rel,h in P['hashes'].items():assert sha(R/rel)==h,rel
 cleanup=json.loads((D/'ipc_cleanup.json').read_text());assert cleanup['runs'][-1]['complete']
 before=json.loads((D/'service_before.json').read_text());after=json.loads((D/'service_restoration.json').read_text());by_name={x['name']:x for x in after}
 for x in before:
  y=by_name[x['name']];assert all(x[k]==y[k] for k in ['cpus','memory','image'])
  assert all(x['state'][k]==y['state'][k] for k in ['Pid','Paused','Running'])
 write(D/'AUDIT.json',dict(complete=True,version='v10',main_cohorts=len(cells),main_requests=len(raw),four_arm_groups=len(checks),model_loads=1,temporal_rounds=P['temporal_rounds'],all_sources_verified=True,all_outputs_equal=True,all_geometry_equal=True,actual_softplus_branch_verified_before_main=True,raw_gate_dtype_shape_stride_recorded=True,materialization_owned_storage_verified=True,external_guard_verified_through_service_restoration=True,external_guard_pid=held['pid'],all_main_warm_thread_lifetime_checks=True,caller8_background_workers=7,main_numerical_separation=True,numerical_cohorts=2,numerical_bitwise_calls=100,strict_ipc_closeout_complete=True,original_cleanup_invocation_successful=not (D/'ipc_cleanup_failure.json').exists(),cleanup_failure_history_retained=(D/'ipc_cleanup_failure.json').exists(),service_state_restored=True,analysis_source_sha256=sha(Path(__file__))))
print('V8 ANALYSIS',len(cells),'/',P['expected_cohorts'],'GROUPS',len(checks),'/',expected_groups,'COMPLETE',full and S['complete'],flush=True)
