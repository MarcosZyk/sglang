"""Matched full-matrix latency and subsequent exclusive-stage comparisons.
Partial matrices never substitute for the original 63-cell aggregate.
"""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,math,statistics
p=argparse.ArgumentParser();p.add_argument('--out',default='reports/kda_system/full_revalidation_20261110');p.add_argument('--audit',action='store_true');a=p.parse_args()
R=Path('/workspace');assert Path('/.dockerenv').exists();O=R/a.out;plan=json.loads((O/'plan.json').read_text());s=json.loads((O/'status.json').read_text())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,obj):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(path)
def export(name,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with (O/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def gm(values):return math.exp(statistics.mean(math.log(x) for x in values)) if values else None
geometries={}
for file in O.glob('geometry_r*.jsonl'):
 with file.open() as f:
  for text in f:
   line=json.loads(text);geometries.setdefault(line['measurement'],[]).append(line)
profiles={}
for file in O.glob('profile_r*.jsonl'):
 with file.open() as f:
  for text in f:
   line=json.loads(text);profiles.setdefault(line['measurement'],[]).append(line)
metrics=['ttft_ms','e2e_ms','tpot_ms'];cells=[];groups={};geometry_checks=[];output_checks=[];raw_requests=[]

def check_geometry(row):
 part=geometries.get(row['measurement'],[])
 assert part,(row['measurement'],'missing geometry')
 assert all(x['mode'] in [1,2] and x['torch_threads']==64 and x['kda_calls']==20 for x in part),(row['measurement'],'unexpected forward geometry')
 assert all(x['tokens']==sum(x['extend_seq_lens_cpu']) if x['mode']==1 else x['tokens']==x['batch_size'] for x in part)
 pre=sum(x['tokens'] for x in part if x['mode']==1);dec=sum(x['tokens'] for x in part if x['mode']==2)
 assert pre==sum(q['input_tokens'] for q in row['requests']),(row['measurement'],pre,'prefill count')
 assert dec==sum(q['output_tokens']-1 for q in row['requests']),(row['measurement'],dec,'decode count')
 expected='optimized' if row['label']=='fixed_optimized' else 'baseline'
 assert all(all(k.startswith(expected+':') for k in x['executed_cores']) and sum(x['executed_cores'].values())==20 for x in part),(row['measurement'],'core selection')
 return dict(measurement=row['measurement'],prefill_tokens=pre,decode_tokens=dec,forward_calls=len(part),decode_batch_sizes=sorted({x['batch_size'] for x in part if x['mode']==2}),actual_core=expected)
for row in s['rows']:
 assert not row['profile_enabled'] and row['geometry_enabled']
 geometry_checks.append(check_geometry(row))
 item=dict(case=row['case'],rep=row['rep'],label=row['label'],offered_cohort_size=row['offered_cohort_size'])
 for metric in metrics:
  values=[q[metric] for q in row['requests'] if q[metric] is not None];assert values
  item[metric]=statistics.median(values)
 item['output_hashes']={q['request']:q['output_sha256'] for q in row['requests']};cells.append(item)
 key=(row['case'],row['rep']);group=groups.setdefault(key,{});assert row['label'] not in group;group[row['label']]=item
 for q in row['requests']:raw_requests.append(dict(case=row['case'],rep=row['rep'],label=row['label'],**{k:q[k] for k in ['request','input_tokens','output_tokens','release_jitter_ms','ttft_ms','e2e_ms','tpot_ms','output_sha256']}))
contrasts=[]
for (case,rep),group in groups.items():
 if set(group)!=set(plan['labels']):continue
 ref=group['legacy_A']['output_hashes'];assert all(x['output_hashes']==ref for x in group.values()),(case,rep,'output mismatch')
 output_checks.append(dict(case=case,rep=rep,all_five_outputs_equal=True,requests=len(ref)))
 for comp,refs in [('all_integrated_repairs',['legacy_A','legacy_B']),('residual_core',['fixed_A','fixed_B']),('shared_bridge',['legacy_A','legacy_B'])]:
  for metric in metrics:
   base=statistics.mean(group[n][metric] for n in refs)
   value=statistics.mean(group[n][metric] for n in ['fixed_A','fixed_B']) if comp=='shared_bridge' else group['fixed_optimized'][metric]
   contrasts.append(dict(case=case,rep=rep,comparison=comp,metric=metric,baseline_mean_ms=base,candidate_ms=value,ratio=base/value,candidate_minus_baseline_ms=value-base,AA_absolute_difference_ms=abs(group[refs[0]][metric]-group[refs[1]][metric]),AA_ratio=group[refs[0]][metric]/group[refs[1]][metric]))
full=len(output_checks)==63 and len(cells)==315
assert full==bool(s['verification_complete']) or (full and not s['verification_complete'])
summary={}
for comp in ['all_integrated_repairs','residual_core','shared_bridge']:
 summary[comp]={}
 for metric in metrics:
  rows=[x for x in contrasts if x['comparison']==comp and x['metric']==metric]
  summary[comp][metric]=dict(paired_cells=len(rows),full_matrix_GM=gm([x['ratio'] for x in rows]) if full else None,per_process_GM={str(rep):gm([x['ratio'] for x in rows if x['rep']==rep]) for rep in range(3)} if full else {},AA_ratio_range=[min(x['AA_ratio'] for x in rows),max(x['AA_ratio'] for x in rows)] if rows else None)
case_summary=[];selected=[]
for comp in ['residual_core','all_integrated_repairs']:
 for case in [c['case_id'] for c in plan['cases']]:
  for metric in metrics:
   rows=sorted([x for x in contrasts if x['comparison']==comp and x['case']==case and x['metric']==metric],key=lambda x:x['rep'])
   if not rows:continue
   stable=full and len(rows)==3 and all(x['ratio']<1 and x['candidate_minus_baseline_ms']>x['AA_absolute_difference_ms'] for x in rows)
   item=dict(case=case,comparison=comp,metric=metric,processes=len(rows),baseline_median_ms=statistics.median(x['baseline_mean_ms'] for x in rows),candidate_median_ms=statistics.median(x['candidate_ms'] for x in rows),paired_GM=gm([x['ratio'] for x in rows]),ratios=[x['ratio'] for x in rows],AA_absolute_differences_ms=[x['AA_absolute_difference_ms'] for x in rows],stable_negative_screen=stable)
   case_summary.append(item)
 if full:
  ranked=sorted([x for x in case_summary if x['comparison']==comp and x['stable_negative_screen']],key=lambda x:math.log(x['paired_GM']))
  for item in ranked:
   if any(x['case']==item['case'] for x in selected):continue
   selected.append(dict(case=item['case'],comparison=comp,trigger_metric=item['metric'],ratios=item['ratios'],reference_labels=['fixed_A','fixed_B'] if comp=='residual_core' else ['legacy_A','legacy_B']))
   if len(selected)==4:break
 if len(selected)==4:break
observer=[]
observer_groups={}
for row in s['observer_rows']:observer_groups.setdefault((row['case'],row['rep']),{})[row['geometry_enabled']]=row
for (case,rep),g in observer_groups.items():
 if len(g)!=2:continue
 assert [q['output_sha256'] for q in g[False]['requests']]==[q['output_sha256'] for q in g[True]['requests']]
 for metric in metrics:
  off=statistics.median(q[metric] for q in g[False]['requests']);on=statistics.median(q[metric] for q in g[True]['requests']);observer.append(dict(case=case,rep=rep,metric=metric,geometry_off_ms=off,geometry_on_ms=on,on_minus_off_ms=on-off,off_over_on=off/on))
# Resource/stage measurements are kept separate from the unprofiled primary matrix.
diag_requests=[];diag_groups={};diag_contrasts=[]
for row in s['diagnosis_rows']:
 check_geometry(row);lines=profiles.get(row['measurement'],[]);assert lines
 item=dict(case=row['case'],rep=row['rep'],comparison=row['comparison'],label=row['label'],output_hashes={q['request']:q['output_sha256'] for q in row['requests']})
 for metric in metrics:item[metric]=statistics.median(q[metric] for q in row['requests'])
 for phase,mode in [('prefill',1),('decode',2)]:
  part=[x for x in lines if x['mode']==mode]
  for key in ['model_forward_ns','kda_core_ns','kda_prepare_ns','conv_prefill_ns','conv_decode_ns','kda_output_norm_ns','moe_ns','caller_cpu_ns']:
   item[phase+'_'+key.removesuffix('_ns')+'_ms']=sum(x.get(key,0) for x in part)/1e6
  item[phase+'_runqueue_ms']=sum(x['caller_schedstat_delta'][1] for x in part)/1e6
  for key in ['minor_faults','major_faults','cpu_system_s','cpu_user_s']:item[phase+'_'+key]=sum(x.get(key,0) for x in part)
  item[phase+'_remaining_forward_ms']=item[phase+'_model_forward_ms']-sum(item[phase+'_'+key+'_ms'] for key in ['kda_core','kda_prepare','conv_prefill','conv_decode','kda_output_norm','moe'])
 diag_requests.append(item);diag_groups.setdefault((row['case'],row['comparison'],row['rep']),{})[row['label']]=item
for (case,comp,rep),group in diag_groups.items():
 refs=['fixed_A','fixed_B'] if comp=='residual_core' else ['legacy_A','legacy_B']
 if set(group)!=set(refs+['fixed_optimized']):continue
 A,B,Q=[group[n] for n in refs+['fixed_optimized']];assert A['output_hashes']==B['output_hashes']==Q['output_hashes']
 for key in A:
  if key in ['rep'] or not isinstance(A[key],(int,float)):continue
  base=statistics.mean([A[key],B[key]]);value=Q[key];diag_contrasts.append(dict(case=case,comparison=comp,rep=rep,metric=key,baseline_mean=base,candidate=value,candidate_minus_baseline=value-base,AA_absolute_difference=abs(A[key]-B[key]),ratio=base/value if value else None))
original=json.loads((R/'reports/kda_system/matched_long_context_20261109/analysis.json').read_text())['original']
analysis=dict(primary_matrix_complete=full,campaign_complete=s['complete'],expected_cohorts=315,completed_cohorts=len(cells),complete_five_arm_cells=len(output_checks),original_GMs={k:original[k] for k in ['e2e_GM','ttft_GM','tpot_GM']},summary=summary,cases=case_summary,geometry_checks=len(geometry_checks),output_checks=output_checks,observer_controls=observer,diagnosis_requests=len(diag_requests),diagnosis_contrasts=diag_contrasts,scope=plan['scope'])
write(O/'analysis.json',analysis);write(O/'diagnosis_selection.json',dict(primary_matrix_complete=full,selected=selected,rule=plan['diagnosis_rule']))
export('requests.csv',raw_requests);export('latency_contrasts.csv',contrasts);export('case_summary.csv',case_summary);export('geometry_checks.csv',geometry_checks);export('observer_controls.csv',observer);export('diagnosis_requests.csv',diag_requests);export('diagnosis_contrasts.csv',diag_contrasts)
lines=['# 修复后原0.975x问题：完整矩阵验证与后续诊断','',f"主验证完成{len(cells)}/315请求组，完整五路径配对{len(output_checks)}/63；完整矩阵={full}，campaign结束={s['complete']}。",'', '三次独立服务进程、原21种workload及原token IDs/output预算。旧baseline A/A、修复版baseline A/A与修复版optimized共五条路径轮转。全部路径采用修正后的环境；修复版使用resident_bridge_v3，未启用尚未集成的caller-owned KDA输出或新调度候选。主验证关闭阶段资源插桩，轻量实际batch/core记录另有同路径开关控制。','', '|比较|TTFT GM|E2E GM|TPOT GM|','|---|---:|---:|---:|']
for comp in summary:
 values=[summary[comp][m]['full_matrix_GM'] for m in metrics];fmt=lambda x:f'{x:.6f}' if x is not None else '未完成，不汇总'
 lines.append('|'+comp+'|'+'|'.join(fmt(x) for x in values)+'|')
lines+=['','原历史E2E/TTFT/TPOT GM为0.974795/0.995317/0.942010。新矩阵分别报告旧baseline→当前修复版的净效果、相同修复桥接路径下KDA core的增量效果和共享桥接路径效果；不将去除环境竞争的共同加速命名为kernel贡献。','',f"后续详细诊断选择：{selected}",'','只有完整主矩阵完成后才按预先固定规则筛选详细诊断。三次process都负面且候选延迟差额超过各自A/A绝对差，作为诊断筛选条件，而非统计显著性证明。详细阶段profile用于比对执行差异，不能替代无插桩主结果。cache容量或fault计数本身不构成cache-miss归因。','', '原始数据：requests.csv、latency_contrasts.csv、case_summary.csv；实际执行geometry_checks.csv；观察开销observer_controls.csv；随后详细诊断diagnosis_contrasts.csv。尚未完成时不产生新的完整63项GM，也不宣称原问题已解决。']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n')
if a.audit:
 assert full and s['complete'] and s['verification_complete'] and s['diagnosis_complete']
 assert len(s['servers'])==3 and len({x['scheduler_affinity']['pid'] for x in s['servers']})==3
 for rel,h in plan['hashes'].items():assert digest(R/rel)==h,rel
 before=json.loads((O/'service_before.json').read_text());after=json.loads((O/'service_restoration.json').read_text());by_name={x['name']:x for x in after}
 for x in before:
  y=by_name[x['name']];assert x['state']['Pid']==y['state']['Pid'] and x['cpus']==y['cpus'] and x['state']['Paused']==y['state']['Paused'] and x['state']['Running']==y['state']['Running']
 write(O/'AUDIT.json',dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),primary_cohorts=315,complete_cells=63,independent_server_processes=3,output_checks=len(output_checks),geometry_checks=len(geometry_checks),all_hashes_verified=True,service_pids_masks_paused_states_restored=True,analysis_sha256=digest(Path(__file__)),diagnosis_requests=len(diag_requests),scope=plan['scope']))
print('FULL MATRIX ANALYSIS',len(cells),'/315','PAIRED',len(output_checks),'/63','COMPLETE',full,'DIAGNOSTIC TARGETS',len(selected),flush=True)
