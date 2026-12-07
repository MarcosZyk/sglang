"""Paired A/A/flow model analysis with exact outputs and execution geometry."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,math,os,statistics
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');p.add_argument('--source');p.add_argument('--output');p.add_argument('--posthoc',action='store_true');a=p.parse_args()
R=Path('/workspace');D=R/(a.source or os.environ.get('AMX_FLOW_MODEL_OUT','reports/kda_system/flow_model_v6_20261110'))
OUT=R/a.output if a.output else D
assert D.is_relative_to(R) and OUT.is_relative_to(R)
assert not a.posthoc or (OUT!=D and not a.audit), 'Posthoc outputs must be isolated; no campaign-completion audit'
OUT.mkdir(exist_ok=True,parents=True)
plan=json.loads((D/'plan.json').read_text());s=json.loads((D/'status.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def gm(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
def export(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
geometry={}
for file in D.glob('geometry_r*.jsonl'):
 for line in file.read_text().splitlines():
  x=json.loads(line);geometry.setdefault(x['measurement'],[]).append(x)
raw=[];cells=[];groups={};checks=[];batch_records=[];contrasts=[];slot_records=[]
latency_metrics=['ttft_ms','e2e_ms','tpot_ms','cohort_elapsed_ms','prefill_core_ms','decode_core_ms','total_core_ms','prefill_preparation_ms','decode_preparation_ms','prefill_model_ms','decode_model_ms']
rates=['e2e_output_tokens_s','decode_model_tokens_s']
def verify_dispatch(line,label):
 assert len(line['kda_geometries'])==line['kda_calls']==20
 expected={}
 for T,H,N,active,lengths,slots in line['kda_geometries']:
  assert T==sum(lengths) and N==len(lengths)==len(slots)
  positive=[L for L,slot in zip(lengths,slots) if L>0 and slot>=0]
  assert active==len(positive)
  core='reference'
  if label=='flow' and positive:
   if line['torch_threads']==64 and all(L==1 for L in positive) and max(lengths)<=1 and active in (1,2,3,4):
    core='decode_caller8' if active<=3 else 'decode_caller16'
   elif max(positive)>16 and active*H>line['torch_threads'] and max(positive)>=2*min(positive):
    core='balanced'
  key=f'{core}:{T}:{H}:{N}';expected[key]=expected.get(key,0)+1
 assert expected==line['executed_cores'],(label,expected,line['executed_cores'])
def canonical_geometry(row,lines):
 # Dynamic allocator identities may differ between cohorts. Freeze a single
 # first-seen bijection for the entire chronological cohort, never per forward.
 mapping={};signature=[];trajectory=[]
 for ordinal,line in enumerate(lines):
  cores=line['kda_geometries']
  assert len(cores)==line['kda_calls']==20
  template=cores[0]
  assert all(core==template for core in cores), 'Layer core input/slot mapping changed within a forward'
  canonical=[]
  for T,H,N,active,lengths,slots in cores:
   assert T==sum(lengths) and N==len(lengths)==len(slots)
   assert all(isinstance(slot,int) for slot in slots)
   live=[slot for length,slot in zip(lengths,slots) if length>0 and slot>=0]
   assert len(live)==len(set(live)), 'Independent live requests alias the same state slot'
   assert active==len(live)
   labels=[]
   for slot in slots:
    if slot>=0:
     if slot not in mapping:mapping[slot]=len(mapping)
     labels.append(mapping[slot])
    else:
     labels.append(slot) # Preserve invalid sentinel values, never relabel them.
   canonical.append([T,H,N,active,lengths,labels])
  assert len(set(mapping.values()))==len(mapping), 'Slot relabeling is not a bijection'
  assert len(mapping)<=row['offered_cohort_size'], 'A request changes its physical slot during the cohort'
  signature.append([line.get(k) for k in ['mode','tokens','batch_size','seq_lens_cpu','extend_seq_lens_cpu','extend_prefix_lens_cpu']]+[canonical])
  trajectory.append(dict(forward=ordinal,mode=line['mode'],raw_slots=template[5],canonical_slots=canonical[0][5],layer_mapping_equal=True))
 assert len(mapping)==row['offered_cohort_size'], 'Not every offered request has a distinct state identity'
 return signature,dict(raw_to_canonical=mapping,forwards=trajectory,bijection=True,independent_live_slots=True,invalid_sentinels_preserved=True,one_mapping_for_entire_cohort=True,all20_layer_inputs_equal=True)
for row in s['rows']:
 if not a.posthoc:
  assert row['runtime_valid'] and row['runtime_check']['complete']
  assert len(row['runtime_check']['rows'])==64 and all(x['alive'] and x['valid'] and x['actual_mask']==str(x['expected_cpu']) for x in row['runtime_check']['rows'])
 assert not row['profile_enabled'] and row['geometry_enabled']
 lines=geometry.get(row['measurement'],[]);assert lines
 # This frozen launch uses extend/decode only; stop rather than misattribute MIXED.
 assert all(x['mode'] in [1,2] and x['torch_threads']==64 for x in lines)
 for x in lines:
  assert x['tokens']==(sum(x['extend_seq_lens_cpu']) if x['mode']==1 else x['batch_size'])
  clocks=x['kda_call_records'];assert len(clocks)==20
  for ordinal,call in enumerate(clocks):
   assert call['core_ordinal']==ordinal
   assert call['preparation_begin_ns']<=call['core_begin_ns']<=call['core_end_ns']<=call['wrapper_return_ns']
   assert call['core_ns']==call['core_end_ns']-call['core_begin_ns']
   assert call['preparation_ns']==call['core_begin_ns']-call['preparation_begin_ns']
   if ordinal==0:assert call['inter_core_gap_ns'] is None
   else:assert call['inter_core_gap_ns']==call['preparation_begin_ns']-clocks[ordinal-1]['wrapper_return_ns']>=0
  assert x['model_forward_ns']>0
  verify_dispatch(x,row['label'])
 assert sum(x['tokens'] for x in lines if x['mode']==1)==sum(q['input_tokens'] for q in row['requests'])
 decode_tokens=sum(x['tokens'] for x in lines if x['mode']==2)
 assert decode_tokens==sum(q['output_tokens']-1 for q in row['requests'])
 cell=dict(case=row['case'],rep=row['rep'],label=row['label'],cohort_elapsed_ms=row['elapsed_ms'],output_ids={q['request']:q['output_ids'] for q in row['requests']})
 for metric in ['ttft_ms','e2e_ms','tpot_ms']:cell[metric]=statistics.median(q[metric] for q in row['requests'])
 for phase,mode in [('prefill',1),('decode',2)]:
  phase_lines=[x for x in lines if x['mode']==mode]
  cell[phase+'_core_ms']=sum(x['kda_core_ns'] for x in phase_lines)/1e6
  cell[phase+'_preparation_ms']=sum(x['kda_prepare_ns'] for x in phase_lines)/1e6
  cell[phase+'_model_ms']=sum(x['model_forward_ns'] for x in phase_lines)/1e6
 cell['total_core_ms']=cell['prefill_core_ms']+cell['decode_core_ms']
 cell['e2e_output_tokens_s']=sum(q['output_tokens'] for q in row['requests'])*1000/row['elapsed_ms']
 cell['decode_model_tokens_s']=decode_tokens*1000/cell['decode_model_ms']
 # Compare execution geometry modulo one cohort-wide allocator-slot bijection.
 cell['geometry_signature'],slot_record=canonical_geometry(row,lines)
 slot_records.append(dict(case=row['case'],rep=row['rep'],label=row['label'],measurement=row['measurement'],**slot_record))
 cell['dispatch']=[x['executed_cores'] for x in lines];cells.append(cell)
 g=groups.setdefault((row['case'],row['rep']),{});assert row['label'] not in g;g[row['label']]=cell
 batch_records.append(dict(case=row['case'],rep=row['rep'],label=row['label'],offered_requests=row['offered_cohort_size'],actual_prefill_batches=[x['batch_size'] for x in lines if x['mode']==1],actual_prefill_tokens=[x['tokens'] for x in lines if x['mode']==1],actual_prefill_lengths=[x.get('extend_seq_lens_cpu') for x in lines if x['mode']==1],actual_decode_batches=sorted({x['batch_size'] for x in lines if x['mode']==2}),dispatch=cell['dispatch']))
 for q in row['requests']:
  raw.append(dict(case=row['case'],rep=row['rep'],label=row['label'],**{k:q[k] for k in ['request','input_tokens','output_tokens','ttft_ms','e2e_ms','tpot_ms','release_jitter_ms','output_sha256']}))
for (case,rep),g in groups.items():
 if set(g)!=set(plan['labels']):continue
 A,B,F=[g[n] for n in plan['labels']]
 assert A['geometry_signature']==B['geometry_signature']==F['geometry_signature'],(case,rep,'execution geometry mismatch')
 assert A['output_ids']==B['output_ids']==F['output_ids'],(case,rep,'generated token IDs mismatch')
 checks.append(dict(case=case,rep=rep,outputs_equal=True,execution_geometry_equal=True,slot_equivalence='one cohort-wide first-seen bijection; raw identities retained',dispatch_verified=True,requests=len(A['output_ids'])))
 for metric in latency_metrics+rates:
  baseline=statistics.mean([A[metric],B[metric]]);value=F[metric]
  ratio=baseline/value if metric in latency_metrics else value/baseline
  contrasts.append(dict(case=case,rep=rep,metric=metric,baseline_mean=baseline,flow=value,improvement_ratio=ratio,flow_minus_baseline=value-baseline,AA_absolute_difference=abs(A[metric]-B[metric]),unit='ms' if metric in latency_metrics else 'tokens/s'))
full=len(cells)==18 and len(checks)==6;results=[]
for case in plan['cases']:
 item=dict(case=case['case_id'],lengths=case['lengths'],B=case['batch_size'],metrics={})
 for metric in latency_metrics+rates:
  rows=sorted([x for x in contrasts if x['case']==case['case_id'] and x['metric']==metric],key=lambda x:x['rep'])
  if rows:
   item['metrics'][metric]=dict(temporal_rounds=len(rows),baseline=statistics.median(x['baseline_mean'] for x in rows),flow=statistics.median(x['flow'] for x in rows),paired_GM=gm([x['improvement_ratio'] for x in rows]),ratios=[x['improvement_ratio'] for x in rows],AA_differences=[x['AA_absolute_difference'] for x in rows],unit=rows[0]['unit'],repeatable_negative_screen=len(rows)==3 and all(x['improvement_ratio']<1 and abs(x['flow_minus_baseline'])>x['AA_absolute_difference'] for x in rows))
 results.append(item)
analysis=dict(complete=full and s['complete'],main_measurements_complete=full,main_runtime_checks=len(s['runtime_checks']),diagnostic_runtime_checks=len(s.get('diagnostic_runtime_checks',[])),captures_completed=len(s.get('captures',[])),model_transfer_policy='B4 caller16 is an experimental model-context transfer trial; use reference if final model decode results are not stably positive',posthoc_analysis_only=a.posthoc,source_campaign_complete=s['complete'],source_directory=str(D.relative_to(R)),source_plan_sha256=sha(D/'plan.json'),source_status_sha256=sha(D/'status.json'),analysis_source_sha256=sha(Path(__file__)),runtime_lifetime_gate='Not recorded in v2; posthoc checks geometry/output only' if a.posthoc else 'Original cold64-team TIDs remain alive with unchanged singleton CPU masks after every cohort',completed_cohorts=len(cells),expected_cohorts=18,complete_pairs=len(checks),expected_pairs=6,model_loads=len(s['servers']),temporal_rounds=3,results=results,output_checks=checks,pool_setup=s['servers'][0].get('pool_setup') if s['servers'] else None,scope=plan['scope'])
write(OUT/'analysis.json',analysis);write(OUT/'slot_relabeling.json',slot_records);export('requests.csv',raw);export('latency_contrasts.csv',contrasts);export('batch_geometry.csv',batch_records)
lines=['# Minimal complete-model KDA flow validation','',
 f"Measured cohorts {len(cells)}/18; complete A/A/flow pairs {len(checks)}/6; one model load; campaign complete={s['complete']}; posthoc analysis-only={a.posthoc}.",'',
 'All arms share the current CPU/model compatibility fixes, gate preparation, BF16 inputs, canonical FP32 state and fresh outputs. Baseline A and B call the same reference core; the flow arm applies the frozen geometry-specific dispatch policy. Three repetitions are temporal rounds in one loaded process, not independent process repetitions.','',
 '|Workload|Input lengths|Baseline TTFT ms|Flow TTFT ms|TTFT ratio|Baseline E2E ms|Flow E2E ms|E2E ratio|Prefill core ratio|Decode core ratio|',
 '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for item in results:
 if 'e2e_ms' not in item['metrics']:continue
 m=item['metrics'];t=m['ttft_ms'];e=m['e2e_ms']
 lines.append(f"|{item['case']}|{item['lengths']}|{t['baseline']:.3f}|{t['flow']:.3f}|{t['paired_GM']:.4f}|{e['baseline']:.3f}|{e['flow']:.3f}|{e['paired_GM']:.4f}|{m['prefill_core_ms']['paired_GM']:.4f}|{m['decode_core_ms']['paired_GM']:.4f}|")
lines+=['',
 '|Workload|Baseline decode model ms|Flow decode model ms|Decode model ratio|Baseline decode tokens/s|Flow decode tokens/s|Throughput ratio|',
 '|---|---:|---:|---:|---:|---:|---:|']
for item in results:
 if 'decode_model_ms' not in item['metrics']:continue
 m=item['metrics'];d=m['decode_model_ms'];r=m['decode_model_tokens_s']
 lines.append(f"|{item['case']}|{d['baseline']:.3f}|{d['flow']:.3f}|{d['paired_GM']:.4f}|{r['baseline']:.3f}|{r['flow']:.3f}|{r['paired_GM']:.4f}|")
lines+=['',
 'Latency ratios are paired mean(reference A,reference B)/flow; throughput ratios are flow/paired-reference. Ratios>1 indicate improvement. Across three temporal rounds the ratio is a geometric mean; displayed milliseconds/tokens per second are medians of the paired values. A/A differences and all per-round ratios are retained.',
 '',
 'Prefill/decode KDA core and operand/gate preparation sum20 layer wrapper clocks over the actual corresponding forwards. Model-phase time sums complete model-forward wall time, without HTTP scheduling/tokenization overhead. Decode model throughput counts31 post-prefill tokens per request divided by summed decode forward time; E2E output throughput includes32 outputs and all cohort HTTP time. requests.csv retains per-input TTFT/E2E/TPOT; batch_geometry.csv preserves actual batches and prefixes rather than assuming the offered B4 cohort runs as one prefill batch.',
 '',
 'Cold model-load time, dedicated pool creation/affinity probe and the three retained1024-token warmups are separately recorded in status.json and pool_setup.json. For v3, cold setup records the actual64 OpenMP worker TIDs/CPUs/masks using the existing diagnostic mapping op; after each cohort HTTP completion, the controller verifies those original TIDs still exist with unchanged singleton CPU masks without opening another parallel region. The posthoc v2 record lacks that lifetime check and supports only its recorded geometry/output/timing observations. Shape-specific workspace setup not covered by that retained warmup remains inside the first corresponding measured request. Stage/rusage/schedstat profiling is off; all arms use shared preparation/core/post-implementation-return wall timestamps,20 ordered call records and directly derived adjacent inter-core gaps, plus two model-forward clocks. The post-main B4 capture drops timing fields and is excluded from main18/warm3/21 runtime checks.',
 '',
 'Strict acceptance requires identical generated token IDs and exact per-forward mode/token/batch/sequence/prefix/core-input geometry modulo one first-seen state-slot bijection per entire cohort. Dynamic absolute slot IDs are allocator identities; raw IDs remain in source geometry and slot_relabeling.json. Live requests must have independent slots, invalid sentinel values are preserved, all20 layer mappings agree, and each cohort uses one stable bijection throughout its time trajectory. Unexpected MIXED forward modes stop phase attribution rather than being silently counted as prefill or decode. ServeGen provides token budgets; the retained source-ID proxy text is not the original production text/image payload.',
 '',
 'The main matrix is two cases and18 cohorts. B4 caller16 is a model-context transfer trial; standalone stress-direction mixed results do not establish its model benefit. The one post-main B4 capture and its diagnostic runtime check are separate and carry no timing claim. It validates integration and measured phase impact; it does not establish cross-process reproducibility or a complete service SLO curve.']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
if a.audit:
 assert full and s['complete'] and len(s['servers'])==1 and len(s['warmups'])==3
 assert len(s['runtime_checks'])==21 and all(x['complete'] for x in s['runtime_checks'])
 assert all(x['runtime_valid'] for x in s['warmups']+s['rows'])
 assert len(raw)==45 and len(checks)==6
 assert s['main_measurements_complete'] and len(s['captures'])==1 and len(s['diagnostic_runtime_checks'])==1
 assert s['diagnostic_runtime_checks'][0]['complete'] and s['captures'][0]['runtime_valid'] and not s['captures'][0]['timing_claims']
 cleanup=json.loads((D/'ipc_cleanup.json').read_text())
 assert cleanup['runs'][-1]['complete'],'Strict own-attempt IPC closeout is required'
 capture=json.loads((D/'capture/receipt.json').read_text())
 assert capture['complete'] and capture['ordered_kda_calls']==20 and not capture['timing_claims']
 assert capture['full_generated_token_ids_equal'] and capture['full_canonical_cohort_geometry_equal'] and capture['states_are_pre_call_fp32']
 assert s['captures'][0]['capture_receipt_sha256']==sha(D/'capture/receipt.json')
 for rel,h in plan['hashes'].items():assert sha(R/rel)==h,rel
 before=json.loads((D/'service_before.json').read_text());after=json.loads((D/'service_restoration.json').read_text());by_name={x['name']:x for x in after}
 for x in before:
  y=by_name[x['name']]
  assert x['state']['Pid']==y['state']['Pid'] and x['cpus']==y['cpus'] and x['state']['Paused']==y['state']['Paused'] and x['state']['Running']==y['state']['Running']
 write(OUT/'AUDIT.json',dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),main_cohorts=18,main_requests=45,complete_pairs=6,model_loads=1,all_sources_verified=True,all_outputs_equal=True,actual_geometry_equal=True,cohort_slot_bijection_verified=True,raw_slots_retained=True,cold_actual_omp64_mapping=True,all21_cohort_thread_lifetime_checks=True,frozen_dispatch_verified=True,cold_pool_setup_recorded=True,caller_logical0_same_scheduler=True,caller_background_workers=22,shared_ordered20_call_timestamps=True,main_and_diagnostic_accounting_separate=True,post_main_capture_cohorts=1,post_main_capture_output_geometry_verified=True,capture_receipt_sha256=sha(D/'capture/receipt.json'),strict_ipc_closeout_complete=True,original_cleanup_invocation_successful=not (D/'ipc_cleanup_failure.json').exists(),cleanup_failure_history_retained=(D/'ipc_cleanup_failure.json').exists(),service_state_restored=True,analysis_sha256=sha(Path(__file__))))
print('FLOW MODEL ANALYSIS',len(cells),'/18','PAIRS',len(checks),'/6','COMPLETE',full and s['complete'],flush=True)
