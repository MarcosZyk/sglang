"""Fair same-repair paired summaries; keep raw milliseconds and actual batches."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,math,os,statistics
p=argparse.ArgumentParser();p.add_argument('--audit',action='store_true');a=p.parse_args()
R=Path('/workspace');assert Path('/.dockerenv').exists();D=R/os.environ.get('AMX_MINIMAL_OUT','reports/kda_system/servegen_minimal_v2_20261110');plan=json.loads((D/'plan.json').read_text());s=json.loads((D/'status.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def gm(xs):return math.exp(statistics.mean(math.log(x) for x in xs))
def export(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with (D/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
geometry={}
for p in D.glob('geometry_r*.jsonl'):
 for line in p.read_text().splitlines():
  x=json.loads(line);geometry.setdefault(x['measurement'],[]).append(x)
raw=[];cells=[];groups={};checks=[];batch_records=[]
for row in s['rows']:
 assert not row['profile_enabled'] and row['geometry_enabled'];lines=geometry.get(row['measurement'],[]);assert lines
 assert all(x['mode'] in [1,2] and x['torch_threads']==64 and x['kda_calls']==20 for x in lines)
 assert all(x['tokens']==sum(x['extend_seq_lens_cpu']) if x['mode']==1 else x['tokens']==x['batch_size'] for x in lines)
 assert sum(x['tokens'] for x in lines if x['mode']==1)==sum(q['input_tokens'] for q in row['requests'])
 assert sum(x['tokens'] for x in lines if x['mode']==2)==sum(q['output_tokens']-1 for q in row['requests'])
 expected='optimized' if row['label']=='fixed_optimized' else 'baseline'
 assert all(all(k.startswith(expected+':') for k in x['executed_cores']) and sum(x['executed_cores'].values())==20 for x in lines)
 cell=dict(case=row['case'],rep=row['rep'],label=row['label'],cohort_elapsed_ms=row['elapsed_ms'],output_hashes={q['request']:q['output_sha256'] for q in row['requests']})
 for metric in ['ttft_ms','e2e_ms','tpot_ms']:cell[metric]=statistics.median(q[metric] for q in row['requests'])
 for phase,mode in [('prefill',1),('decode',2)]:
  cell[phase+'_core_ms']=sum(x['kda_core_ns'] for x in lines if x['mode']==mode)/1e6
  cell[phase+'_preparation_ms']=sum(x['kda_prepare_ns'] for x in lines if x['mode']==mode)/1e6
 cell['total_core_ms']=cell['prefill_core_ms']+cell['decode_core_ms']
 for phase,mode in [('prefill',1),('decode',2)]:
  relevant=[x for x in lines if x['mode']==mode]
  assert all(x.get('layer1_calls')==1 for x in relevant),(row['measurement'],phase,'missing selected layer')
  cell[phase+'_layer1_ms']=sum(x['layer1_ns'] for x in relevant)/1e6
  cell[phase+'_layer1_core_ms']=sum(x['layer1_core_ns'] for x in relevant)/1e6
  cell[phase+'_layer1_prepare_ms']=sum(x['layer1_prepare_ns'] for x in relevant)/1e6
 cell['geometry_signature']=[[x.get(k) for k in ['mode','tokens','batch_size','seq_lens_cpu','extend_seq_lens_cpu','extend_prefix_lens_cpu']] for x in lines];cells.append(cell)
 g=groups.setdefault((row['case'],row['rep']),{});assert row['label'] not in g;g[row['label']]=cell
 batch_records.append(dict(case=row['case'],rep=row['rep'],label=row['label'],offered_requests=row['offered_cohort_size'],actual_prefill_batches=[x['batch_size'] for x in lines if x['mode']==1],actual_prefill_tokens=[x['tokens'] for x in lines if x['mode']==1],actual_decode_batches=sorted({x['batch_size'] for x in lines if x['mode']==2})))
 for q in row['requests']:raw.append(dict(case=row['case'],rep=row['rep'],label=row['label'],**{k:q[k] for k in ['request','input_tokens','output_tokens','ttft_ms','e2e_ms','tpot_ms','release_jitter_ms','output_sha256']}))
metrics=['ttft_ms','e2e_ms','tpot_ms','cohort_elapsed_ms','prefill_core_ms','decode_core_ms','total_core_ms','prefill_layer1_ms','decode_layer1_ms','prefill_layer1_core_ms','decode_layer1_core_ms'];contrasts=[]
for (case,rep),g in groups.items():
 if set(g)!=set(plan['labels']):continue
 A,B,Q=[g[n] for n in plan['labels']];assert A['geometry_signature']==B['geometry_signature']==Q['geometry_signature'],(case,rep,'execution geometry mismatch')
 output_equal=A['output_hashes']==B['output_hashes']==Q['output_hashes']
 checks.append(dict(case=case,rep=rep,all_three_outputs_equal=output_equal,all_three_execution_plans_equal=True,requests=len(A['output_hashes'])))
 for m in metrics:
  base=statistics.mean([A[m],B[m]]);v=Q[m];contrasts.append(dict(case=case,rep=rep,metric=m,baseline_mean_ms=base,optimized_ms=v,ratio=base/v,optimized_minus_baseline_ms=v-base,AA_absolute_difference_ms=abs(A[m]-B[m])))
full=len(cells)==54 and len(checks)==18;results=[]
for case in plan['cases']:
 item=dict(case=case['case_id'],lengths=case['lengths'],B=case['batch_size'],total_input_tokens=case['total_input_tokens'],max_over_min=case['max_over_min'],metrics={})
 for m in metrics:
  rows=sorted([x for x in contrasts if x['case']==case['case_id'] and x['metric']==m],key=lambda x:x['rep'])
  if rows:
   item['metrics'][m]=dict(processes=len(rows),baseline_ms=statistics.median(x['baseline_mean_ms'] for x in rows),optimized_ms=statistics.median(x['optimized_ms'] for x in rows),paired_GM=gm([x['ratio'] for x in rows]),ratios=[x['ratio'] for x in rows],AA_differences_ms=[x['AA_absolute_difference_ms'] for x in rows],repeatable_negative_screen=len(rows)==3 and all(x['ratio']<1 and x['optimized_minus_baseline_ms']>x['AA_absolute_difference_ms'] for x in rows))
 results.append(item)
observer=[];og={}
for row in s['observers']:og.setdefault(row['rep'],{})[row['geometry_enabled']]=row
for rep,g in og.items():
 if len(g)!=2:continue
 assert [q['output_sha256'] for q in g[False]['requests']]==[q['output_sha256'] for q in g[True]['requests']]
 for m in ['ttft_ms','e2e_ms','tpot_ms']:
  off=statistics.median(q[m] for q in g[False]['requests']);on=statistics.median(q[m] for q in g[True]['requests']);observer.append(dict(rep=rep,metric=m,off_ms=off,on_ms=on,on_minus_off_ms=on-off))
summary={m:gm([x['ratio'] for x in contrasts if x['metric']==m]) for m in metrics} if full else None
analysis=dict(complete=full and s['complete'],full_matrix=full,completed_cohorts=len(cells),expected_cohorts=54,complete_pairs=len(checks),expected_pairs=18,results=results,full_GMs=summary,output_checks=checks,all_outputs_identical=all(x['all_three_outputs_equal'] for x in checks),observer_controls=observer,scope=plan['scope'])
write(D/'analysis.json',analysis);export('requests.csv',raw);export('latency_contrasts.csv',contrasts);export('batch_geometry.csv',batch_records);export('observer_controls.csv',observer)
lines=['# A3B 最终 AMX KDA 与参数调优 GPU 数据流 CPU 迁移版：完整推理','',f"主测量{len(cells)}/54请求组，完整A/A/A-B配对{len(checks)}/18，完整矩阵={full}，campaign结束={s['complete']}。",'', '两种实现共享CPU环境修复、resident_bridge_v3的CM卷积和自适应norm、模型/权重/BF16/AMX配置；唯一差异是完整 KDA core：参数调优 GPU 数据流 CPU 迁移版 C64/V64 与最终 AMX owner/direct-solve C32/mode7/cache13。旧未修复baseline不进入此报告。六种输入来自ServeGen全局p10/p50/p99和中位数长度样本池；B4异长与等长均为5144输入tokens。输出统一128，源输出保留为provenance。','', '|workload|输入长度|B|独立进程数|baseline E2E ms|optimized E2E ms|E2E比值|TTFT比值|prefill core比值|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
for x in results:
 if 'e2e_ms' not in x['metrics']:continue
 e=x['metrics']['e2e_ms'];t=x['metrics']['ttft_ms'];k=x['metrics']['prefill_core_ms']
 lines.append(f"|{x['case']}|{x['lengths']}|{x['B']}|{e['processes']}|{e['baseline_ms']:.3f}|{e['optimized_ms']:.3f}|{e['paired_GM']:.4f}|{t['paired_GM']:.4f}|{k['paired_GM']:.4f}|")
lines+=['',f'完整18配对的GM（完整后才输出）：{summary}','', '比值定义为每个进程中两个相同baseline耗时的均值除以optimized，再跨进程取几何平均。表内绝对值为配对基线/候选的跨进程中位数，故不要求两个展示median的商严格等于GM。组内请求latency取median，另存cohort最后完成耗时。core是既有wrapper时钟累计，不是完整模型latency；主测量无阶段rusage/schedstat插桩。','', 'batch_geometry.csv记录实际prefill/decode批次，不把同时提交数等同于kernel实际batch。requests.csv保留全部原始毫秒，latency_contrasts.csv保留每次配对差额和A/A波动。只完成一轮时不命名为稳定收益或稳定退化。','', 'ServeGen公开数据提供生成的token预算，本文保留源sample ID及输入长度，使用确定性代理文本；不宣称恢复原生产prompt/image或native image inference。选择规则独立于先前speedup。']
(D/'REPORT.md').write_text('\n'.join(lines)+'\n')
if a.audit:
 assert full and s['complete'] and len(s['servers'])==3 and len({x['scheduler_affinity']['pid'] for x in s['servers']})==3
 for rel,h in plan['hashes'].items():assert sha(R/rel)==h,rel
 before=json.loads((D/'service_before.json').read_text());after=json.loads((D/'service_restoration.json').read_text());by_name={x['name']:x for x in after}
 for x in before:
  y=by_name[x['name']];assert x['state']['Pid']==y['state']['Pid'] and x['cpus']==y['cpus'] and x['state']['Paused']==y['state']['Paused'] and x['state']['Running']==y['state']['Running']
 write(D/'AUDIT.json',dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),primary_cohorts=54,primary_requests=len(raw),complete_pairs=18,independent_server_processes=3,all_sources_verified=True,all_outputs_equal=all(x['all_three_outputs_equal'] for x in checks),actual_geometry_verified=True,shared_repairs_verified_by_frozen_three_label_runtime=True,service_state_restored=True,analysis_sha256=sha(Path(__file__))))
print('MINIMAL ANALYSIS',len(cells),'/54','PAIRS',len(checks),'/18','FULL',full,flush=True)
