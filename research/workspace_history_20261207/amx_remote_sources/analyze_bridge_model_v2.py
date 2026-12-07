"""Matched full-model bridge ablation; disjoint forward partition and raw requests."""
from pathlib import Path
import json,csv,statistics,datetime,hashlib
R=Path('/workspace');assert Path('/.dockerenv').exists();O=R/'reports/kda_system/bridge_model_v2_20261109';plan=json.loads((O/'plan.json').read_text());status=json.loads((O/'status.json').read_text());profiles=[json.loads(x) for x in (O/'forward_profile.jsonl').read_text().splitlines()];requests=[];contrasts=[];checks=[];groups={}
for row in status['rows']:
 assert len(row['requests'])==1
 req=row['requests'][0];part=[p for p in profiles if p['measurement']==row['measurement']]
 assert all(p['mode'] in ['1','2','ForwardMode.EXTEND','ForwardMode.DECODE'] for p in part)
 assert all((p['tokens']==sum(p['extend_seq_lens_cpu'])) if p['mode'] in ['1','ForwardMode.EXTEND'] else (p['tokens']==p['batch_size'] and 'extend_seq_lens_cpu' not in p) for p in part)
 assert sum(p['tokens'] for p in part if p['mode'] in ['1','ForwardMode.EXTEND'])==req['input_tokens']
 assert len([p for p in part if p['mode'] in ['2','ForwardMode.DECODE']])==req['output_tokens']-1
 metrics={k:req[k] for k in ['e2e_ms','ttft_ms','tpot_ms']}
 for phase in ['prefill','decode']:
  lines=[p for p in part if (p['mode'] in ['2','ForwardMode.DECODE'])==(phase=='decode')]
  for key in ['model_forward_ns','kda_core_ns','kda_prepare_ns','conv_prefill_ns','conv_decode_ns','kda_output_norm_ns','moe_ns','caller_cpu_ns']:
   metrics[phase+'_'+key.removesuffix('_ns')+'_ms']=sum(p.get(key,0) for p in lines)/1e6
  metrics[phase+'_runqueue_ms']=sum(p['caller_schedstat_delta'][1] for p in lines)/1e6
  for key in ['minor_faults','major_faults','cpu_system_s','cpu_user_s']:metrics[phase+'_'+key]=sum(p.get(key,0) for p in lines)
  # Conv/norm are subsets of KDA attention; only the remainder is added to them.
  metrics[phase+'_remaining_forward_ms']=metrics[phase+'_model_forward_ms']-sum(metrics[phase+'_'+key+'_ms'] for key in ['kda_core','kda_prepare','conv_prefill','conv_decode','kda_output_norm','moe'])
 item=dict(case=row['case'],rep=row['rep'],label=row['label'],input_tokens=req['input_tokens'],output_tokens=req['output_tokens'],output_sha256=req['output_sha256'],**metrics);requests.append(item);groups.setdefault((row['case'],row['rep']),{})[row['label']]=item
for (case,rep),g in groups.items():
 if len(g)!=4:continue
 A,B=g['baseline_A'],g['baseline_B'];checks.append(dict(case=case,rep=rep,AA_equal=A['output_sha256']==B['output_sha256'],all_candidates_equal=all(g[n]['output_sha256']==A['output_sha256'] for n in ['both','both_cm'])))
 for label in ['both','both_cm']:
  C=g[label]
  for key in A:
   if not isinstance(A[key],(float,int)) or key in ['rep','input_tokens','output_tokens']:continue
   base=statistics.mean([A[key],B[key]]);v=C[key];contrasts.append(dict(case=case,rep=rep,label=label,metric=key,baseline_mean=base,candidate=v,candidate_minus_baseline=v-base,AA_absolute_difference=abs(A[key]-B[key]),ratio=base/v if v else None))
def export(name,rows):
 if not rows:return
 with (O/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
export('requests.csv',requests);export('contrasts.csv',contrasts)
lines=['# 完整48B-A3B：共享CPU桥接路径修复的独立消融','',f"完成{len(status['rows'])}/24次计时请求、warmup {len(status['warmups'])}/6；complete={status['complete']}。所有label始终使用同一个旧kda_system C32/mode7 core，未设置allocator阈值。三个同模型时序轮次；baseline_A/B同路径。both和both_cm包含同一个norm修复，只改变卷积extended输入布局；KDA core未变。",'', '|case|修复|baseline TTFT ms|候选 TTFT ms|TTFT配对比值|baseline E2E ms|候选 E2E ms|E2E配对比值|','|---|---|---:|---:|---:|---:|---:|---:|']
for case in sorted({r['case'] for r in requests}):
 for label in ['both','both_cm']:
  rows={metric:[x for x in contrasts if x['case']==case and x['label']==label and x['metric']==metric] for metric in ['ttft_ms','e2e_ms']}
  if not all(rows.values()):continue
  t,e=[rows[m] for m in ['ttft_ms','e2e_ms']];med=lambda rs,k:statistics.median(x[k] for x in rs);lines.append(f"|{case}|{label}|{med(t,'baseline_mean'):.3f}|{med(t,'candidate'):.3f}|{med(t,'ratio'):.3f}|{med(e,'baseline_mean'):.3f}|{med(e,'candidate'):.3f}|{med(e,'ratio'):.3f}|")
lines += ['','原始逐请求毫秒在requests.csv；每一轮forward、conv、norm、core、MoE、caller CPU/runqueue/fault差额与同路径A/A波动在contrasts.csv。conv/norm与KDA attention存在嵌套关系，排他总量只将core、preparation、conv、norm、MoE和remaining_forward相加。聚合process CPU不是墙钟；minor fault计数不是cache-miss计数。','',f'输出三元/消融一致性：{checks}','', 'workspace首次分配/触页见server.log的BRIDGE_WORKSPACE_SETUP；冷setup被包含在warmup请求，不声称免费。cache按thread/operator限制三种shape；BF16返回值始终新建，另有输入shape切换、continued state和live-output所有权的独立验证。','', '此组验证新发现的共用内存成本能否传递到完整模型，不反推出旧分离63项campaign的精确0.974795×根因。']
(O/'REPORT.md').write_text('\n'.join(lines)+'\n');(O/'analysis.json').write_text(json.dumps(dict(complete=status['complete'],requests=len(requests),output_checks=checks),indent=2)+'\n')
if status['complete']:
 assert len(requests)==24 and len(status['warmups'])==6 and len(checks)==6 and all(c['AA_equal'] and c['all_candidates_equal'] for c in checks)
 assert all(hashlib.sha256((R/f).read_bytes()).hexdigest()==h for f,h in plan['hashes'].items())
 before=json.loads((O/'service_before.json').read_text());after=json.loads((O/'service_restoration.json').read_text());assert all(a['state']['Pid']==b['state']['Pid'] and a['cpus']==b['cpus'] and not b['state']['Paused'] for a,b in zip(before,after))
 validation=json.loads((R/'reports/kda_system/bridge_diagnosis_20261109/resident_v2_module_validation.json').read_text());assert validation['complete'] and validation['source_sha256']==hashlib.sha256((R/'research/kda_system/resident_bridge_v2.py').read_bytes()).hexdigest()
 (O/'AUDIT.json').write_text(json.dumps(dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),requests=24,warmups=6,output_checks=checks,source_hashes_verified=len(plan['hashes']),analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),phase_geometry_verified=True,service_pids_masks_restored=True,scope=plan['scope']),indent=2)+'\n')
print('\n'.join(lines[:15]),flush=True)
