"""Active/pause/restore full-model prefill intervention; no kernel-speedup claim."""
from pathlib import Path
import collections,csv,datetime,hashlib,json,statistics
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/matched_environment_20261109';P=O/'plan.json';plan=json.loads(P.read_text());status=json.loads((O/'status.json').read_text())
for rel,h in plan['hashes'].items():assert hashlib.sha256((R/rel).read_bytes()).hexdigest()==h,rel
profile=collections.defaultdict(list)
p=O/'forward_profile.jsonl'
if p.exists():
 for line in p.read_text().splitlines():
  try:z=json.loads(line)
  except json.JSONDecodeError:continue
  profile[z['measurement']].append(z)
def export(name,rows):
 if not rows:return
 with (O/name).open('w',newline='') as f:
  keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
raw=[];stages=[];groups=collections.defaultdict(dict)
phase_names=['conv_prefill','conv_decode','kda_output_norm','kda_q_proj','kda_k_proj','kda_v_proj','kda_o_proj','kda_f_proj','kda_g_proj','kda_b_proj','kda_beta_proj','kda_f_a_proj','kda_f_b_proj','kda_g_a_proj','kda_g_b_proj','kda_attention','moe','moe_routed','moe_shared','moe_router','moe_topk']
for row in status['rows']:
 sample=row['requests'][0];forwards=profile[row['measurement']];prefills=[z for z in forwards if z['mode']=='1'];decodes=[z for z in forwards if z['mode']=='2']
 rec=dict(rep=row['rep'],environment_phase=row['environment_phase'],phase_id=row['phase_id'],label=row['label'],measurement=row['measurement'],input_tokens=sample['input_tokens'],output_tokens=sample['output_tokens'],first_event_completion_tokens=sample['events'][0]['tokens'],ttft_ms=sample['ttft_ms'],e2e_ms=sample['e2e_ms'],tpot_ms=sample['tpot_ms'],output_sha256=sample['output_sha256'],prefill_forward_ms=sum(z['model_forward_ns'] for z in prefills)/1e6,prefill_caller_cpu_ms=sum(z['caller_cpu_ns'] for z in prefills)/1e6,prefill_runqueue_ms=sum(z['caller_schedstat_delta'][1] for z in prefills)/1e6,prefill_core_ms=sum(z['kda_core_ns'] for z in prefills)/1e6,prefill_prepare_ms=sum(z['kda_prepare_ns'] for z in prefills)/1e6,prefill_minor_faults=sum(z['minor_faults'] for z in prefills),prefill_major_faults=sum(z['major_faults'] for z in prefills),prefill_process_system_ms=sum(z['cpu_system_s'] for z in prefills)*1000,prefill_process_user_ms=sum(z['cpu_user_s'] for z in prefills)*1000,decode_forward_ms=sum(z['model_forward_ns'] for z in decodes)/1e6)
 raw.append(rec);groups[(row['rep'],row['environment_phase'])][row['label']]=rec
 for mode,zs in [('prefill',prefills),('decode',decodes)]:
  for phase in phase_names:
   if not any(phase+'_ns' in z for z in zs):continue
   stages.append(dict(rep=row['rep'],environment_phase=row['environment_phase'],label=row['label'],mode=mode,phase=phase,wall_ms=sum(z.get(phase+'_ns',0) for z in zs)/1e6,caller_cpu_ms=sum(z.get(phase+'_caller_cpu_ns',0) for z in zs)/1e6,minor_faults=sum(z.get(phase+'_ru_minflt',0) for z in zs),major_faults=sum(z.get(phase+'_ru_majflt',0) for z in zs),process_user_ms=sum(z.get(phase+'_ru_utime',0) for z in zs)*1000,process_system_ms=sum(z.get(phase+'_ru_stime',0) for z in zs)*1000))
export('requests.csv',raw);export('phase_resources.csv',stages)
paired=[]
for (rep,environment),d in sorted(groups.items()):
 if set(d)!= {'baseline_A','baseline_B','optimized'}:continue
 a,b,o=d['baseline_A'],d['baseline_B'],d['optimized'];paired.append(dict(rep=rep,environment_phase=environment,baseline_A_ttft_ms=a['ttft_ms'],baseline_B_ttft_ms=b['ttft_ms'],optimized_ttft_ms=o['ttft_ms'],baseline_A_runqueue_ms=a['prefill_runqueue_ms'],baseline_B_runqueue_ms=b['prefill_runqueue_ms'],optimized_runqueue_ms=o['prefill_runqueue_ms'],ttft_AB_ratio=(a['ttft_ms']+b['ttft_ms'])/2/o['ttft_ms'],ttft_AA_ratio=a['ttft_ms']/b['ttft_ms']))
export('paired.csv',paired)
attribution=[]
for (rep,environment),d in sorted(groups.items()):
 if set(d)!= {'baseline_A','baseline_B','optimized'}:continue
 rec=dict(rep=rep,environment_phase=environment)
 for key in ['prefill_forward_ms','prefill_caller_cpu_ms','prefill_runqueue_ms','prefill_core_ms','prefill_prepare_ms','prefill_minor_faults','prefill_process_system_ms']:
  baseline=(d['baseline_A'][key]+d['baseline_B'][key])/2;optimized=d['optimized'][key]
  rec[key+'_baseline']=baseline;rec[key+'_optimized']=optimized;rec[key+'_delta']=optimized-baseline;rec[key+'_AA_abs_difference']=abs(d['baseline_A'][key]-d['baseline_B'][key])
 rec['unaccounted_wall_delta_ms']=rec['prefill_forward_ms_delta']-rec['prefill_caller_cpu_ms_delta']-rec['prefill_runqueue_ms_delta']
 rec['prefill_forward_ratio']=rec['prefill_forward_ms_baseline']/rec['prefill_forward_ms_optimized'];attribution.append(rec)
export('forward_delta_attribution.csv',attribution)
cycles=[]
for rep in range(3):
 d={r['environment_phase']:r for r in raw if r['rep']==rep and r['label']=='baseline_A'}
 if set(d)!= {'active','paused','restored'}:continue
 cycles.append(dict(rep=rep,**{phase+'_'+metric:d[phase][metric] for phase in ['active','paused','restored'] for metric in ['ttft_ms','prefill_forward_ms','prefill_runqueue_ms','prefill_caller_cpu_ms','prefill_core_ms','prefill_minor_faults','prefill_process_system_ms']}))
export('reversal_cycles.csv',cycles)
summary=dict(complete=status['complete'],utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed_cohorts=len(raw),expected_cohorts=len(plan['order']),complete_triplets=len(paired),complete_reversal_cycles=len(cycles),scope='Same loaded complete A3B model, exact2048-token B1 input from original campaign, output2 to isolate TTFT. Both project standby containers active/pause/restored, three temporal cycles. Environment intervention, not a kernel contribution; does not reproduce original O128 E2E or all63 original ratios. Additional counters are nested resource measurements; MoE children are not added to MoE and KDA subcomponents are not added to KDAattention. Wall/caller CPU and aggregate process CPU have different units and meanings.',paired=paired,cycles=cycles,output_hashes=sorted({r['output_sha256'] for r in raw}),plan_sha256=hashlib.sha256(P.read_bytes()).hexdigest())
(O/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
text=['# 完整模型prefill的同核竞争反向干预','',f'更新{summary["utc"]}；{len(raw)}/{len(plan["order"])}请求，完整cycle {len(cycles)}/3，complete={status["complete"]}。','',summary['scope'],'','|cycle|active TTFT ms|paused TTFT ms|restored TTFT ms|active runqueue ms|paused runqueue ms|restored runqueue ms|','|---:|---:|---:|---:|---:|---:|---:|']
for r in cycles:text.append(f'|{r["rep"]}|{r["active_ttft_ms"]:.3f}|{r["paused_ttft_ms"]:.3f}|{r["restored_ttft_ms"]:.3f}|{r["active_prefill_runqueue_ms"]:.3f}|{r["paused_prefill_runqueue_ms"]:.3f}|{r["restored_prefill_runqueue_ms"]:.3f}|')
text+=['','## 各阶段的原始耗时和缺页','', 'phase_resources.csv保留每请求、prefill/decode、卷积、投影、输出norm和MoE阶段的wall、同线程CPU、minor/major faults及聚合process user/system CPU时间。paired.csv保留每个环境阶段的A/A与A/B，reversal_cycles.csv保留相同baseline_A的三次反向干预。CPU队列等待、算术CPU消耗和内存管理的system CPU不能互相替代。','', '此处只要相同baseline的active→paused→restored延迟与runqueue重复逆转，便能建立完整模型prefill受到同核竞争影响的因果证据；全矩阵0.975×的相对bias还需看原case配对及A/A差异，不能直接等同于这个共同减速比例。']
(O/'REPORT.md').write_text('\n'.join(text)+'\n');print('ENVIRONMENT ANALYSIS',len(raw),len(cycles),status['complete'],flush=True)
for r in cycles:print('REVERSAL',r,flush=True)
