"""Paired A/A/flow model analysis with exact outputs and execution geometry."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,math,os,statistics
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');a=p.parse_args()
R=Path('/workspace');D=R/os.environ.get('AMX_FLOW_MODEL_OUT','reports/kda_system/flow_model_v2_20261110')
plan=json.loads((D/'plan.json').read_text());s=json.loads((D/'status.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def gm(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
def export(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (D/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
geometry={}
for file in D.glob('geometry_r*.jsonl'):
 for line in file.read_text().splitlines():
  x=json.loads(line);geometry.setdefault(x['measurement'],[]).append(x)
raw=[];cells=[];groups={};checks=[];batch_records=[];contrasts=[]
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
    core='decode_pool8' if active<=3 else 'decode_pool16'
   elif max(positive)>16 and active*H>line['torch_threads'] and max(positive)>=2*min(positive):
    core='balanced'
  key=f'{core}:{T}:{H}:{N}';expected[key]=expected.get(key,0)+1
 assert expected==line['executed_cores'],(label,expected,line['executed_cores'])
for row in s['rows']:
 assert not row['profile_enabled'] and row['geometry_enabled']
 lines=geometry.get(row['measurement'],[]);assert lines
 # This frozen launch uses extend/decode only; stop rather than misattribute MIXED.
 assert all(x['mode'] in [1,2] and x['torch_threads']==64 for x in lines)
 for x in lines:
  assert x['tokens']==(sum(x['extend_seq_lens_cpu']) if x['mode']==1 else x['batch_size'])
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
 # Prefix/batch/sequence geometry and all20 core input mappings must be identical.
 cell['geometry_signature']=[[x.get(k) for k in ['mode','tokens','batch_size','seq_lens_cpu','extend_seq_lens_cpu','extend_prefix_lens_cpu','kda_geometries']] for x in lines]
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
 checks.append(dict(case=case,rep=rep,outputs_equal=True,execution_geometry_equal=True,dispatch_verified=True,requests=len(A['output_ids'])))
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
analysis=dict(complete=full and s['complete'],completed_cohorts=len(cells),expected_cohorts=18,complete_pairs=len(checks),expected_pairs=6,model_loads=len(s['servers']),temporal_rounds=3,results=results,output_checks=checks,pool_setup=s['servers'][0].get('pool_setup') if s['servers'] else None,scope=plan['scope'])
write(D/'analysis.json',analysis);export('requests.csv',raw);export('latency_contrasts.csv',contrasts);export('batch_geometry.csv',batch_records)
lines=['# Minimal complete-model KDA flow validation','',
 f"Measured cohorts {len(cells)}/18; complete A/A/flow pairs {len(checks)}/6; one model load; campaign complete={s['complete']}.",'',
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
 'Cold model-load time, dedicated pool creation/affinity probe and the three retained1024-token warmups are separately recorded in status.json and pool_setup.json. Shape-specific workspace setup not covered by that retained warmup remains inside the first corresponding measured request. Stage/rusage/schedstat profiling is off; all arms use the same core/preparation clocks and two model-forward wall-clock reads.',
 '',
 'Strict acceptance requires identical generated token IDs and exact per-forward mode/token/batch/sequence/prefix/core-input geometry. Unexpected MIXED forward modes stop phase attribution rather than being silently counted as prefill or decode. ServeGen provides token budgets; the retained source-ID proxy text is not the original production text/image payload.',
 '',
 'The main matrix is deliberately two cases and18 cohorts. It validates integration and measured phase impact; it does not establish cross-process reproducibility or a complete service SLO curve.']
(D/'REPORT.md').write_text('\n'.join(lines)+'\n')
if a.audit:
 assert full and s['complete'] and len(s['servers'])==1 and len(s['warmups'])==3
 assert len(raw)==45 and len(checks)==6
 for rel,h in plan['hashes'].items():assert sha(R/rel)==h,rel
 before=json.loads((D/'service_before.json').read_text());after=json.loads((D/'service_restoration.json').read_text());by_name={x['name']:x for x in after}
 for x in before:
  y=by_name[x['name']]
  assert x['state']['Pid']==y['state']['Pid'] and x['cpus']==y['cpus'] and x['state']['Paused']==y['state']['Paused'] and x['state']['Running']==y['state']['Running']
 write(D/'AUDIT.json',dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),main_cohorts=18,main_requests=45,complete_pairs=6,model_loads=1,all_sources_verified=True,all_outputs_equal=True,actual_geometry_equal=True,frozen_dispatch_verified=True,cold_pool_setup_recorded=True,service_state_restored=True,analysis_sha256=sha(Path(__file__))))
print('FLOW MODEL ANALYSIS',len(cells),'/18','PAIRS',len(checks),'/6','COMPLETE',full and s['complete'],flush=True)
