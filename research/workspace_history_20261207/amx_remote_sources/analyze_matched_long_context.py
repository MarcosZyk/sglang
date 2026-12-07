"""Reconstruct original aggregation and localize matched-cohort latency deltas.
All analysis is inside Docker; incomplete triplets stay outside paired results.
"""
from pathlib import Path
import collections,csv,datetime,hashlib,json,math,statistics
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/matched_long_context_20261109';P=O/'plan.json'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gm(x):return math.exp(statistics.mean(math.log(v) for v in x)) if x else None
def export(name,rows):
 if not rows:return
 with (O/name).open('w',newline='') as f:
  keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
plan=json.loads(P.read_text());status=json.loads((O/'status.json').read_text())
for rel,h in plan['hashes'].items():assert digest(R/rel)==h,rel
original=R/'reports/servegen_evaluation/a3b';cells={};receipts=[]
for p in sorted(original.glob('*_main.json')):
 j=json.loads(p.read_text())
 if not j.get('complete') or j['cores']!=64:continue
 receipts.append(dict(path=str(p.relative_to(R)),sha256=digest(p)))
 for row in j['rows']:cells.setdefault((j['rep'],row['case_id']),{})[j['variant']]=row
oldrows=[]
for (rep,case),d in sorted(cells.items()):
 if set(d)!= {'baseline','optimized'}:continue
 row=dict(rep=rep,case=case)
 for metric in ['ttft_ms','e2e_ms','tpot_ms']:
  b=[x[metric] for x in d['baseline']['requests'] if x.get(metric) is not None];o=[x[metric] for x in d['optimized']['requests'] if x.get(metric) is not None]
  if b and o:row[metric+'_baseline']=statistics.median(b);row[metric+'_optimized']=statistics.median(o);row[metric+'_ratio']=statistics.median(b)/statistics.median(o)
 oldrows.append(row)
assert len(oldrows)==63 and abs(gm([z['e2e_ms_ratio'] for z in oldrows])-0.9747949726515697)<1e-12
export('original63.csv',oldrows)
metrics=['model_forward_ms','kda_core_ms','kda_prepare_ms','remaining_kda_attention_ms','moe_ms','remaining_model_ms','moe_routed_ms','moe_router_ms','moe_topk_ms','moe_shared_ms','caller_cpu_ms','runqueue_ms','process_user_ms','process_system_ms','minor_faults','major_faults','voluntary_switches','involuntary_switches']
profiles=collections.defaultdict(list)
p=O/'forward_profile.jsonl'
if p.exists():
 for line in p.read_text().splitlines():
  try:z=json.loads(line)
  except json.JSONDecodeError:continue
  profiles[z['measurement']].append(z)
cohorts=[];raw=[];phaserows=[]
for row in status['rows']+status.get('overhead_rows',[]):
 forwards=profiles.get(row['measurement'],[]);c=dict(measurement=row['measurement'],case=row['case'],rep=row['rep'],label=row['label'],profile_enabled=row['profile_enabled'],offered_cohort_size=row['offered_cohort_size'],elapsed_ms=row['elapsed_ms'],forwards=len(forwards))
 for metric in ['ttft_ms','tpot_ms','e2e_ms','release_jitter_ms']:
  values=[r[metric] for r in row['requests'] if r.get(metric) is not None];c[metric]=statistics.median(values) if values else None
 for r in row['requests']:
  raw.append(dict(measurement=row['measurement'],case=row['case'],rep=row['rep'],label=row['label'],profile_enabled=row['profile_enabled'],request=r['request'],input_tokens=r['input_tokens'],output_tokens=r['output_tokens'],ttft_ms=r['ttft_ms'],tpot_ms=r['tpot_ms'],e2e_ms=r['e2e_ms'],release_jitter_ms=r['release_jitter_ms'],output_sha256=r['output_sha256']))
 totals={k:0 for k in metrics};modes=collections.Counter()
 for z in forwards:
  mode='decode' if 'DECODE' in z['mode'] or z['mode']=='2' else 'prefill'
  partition=dict(model_forward_ms=z['model_forward_ns']/1e6,kda_core_ms=z['kda_core_ns']/1e6,kda_prepare_ms=z['kda_prepare_ns']/1e6,remaining_kda_attention_ms=(z.get('kda_attention_ns',0)-z['kda_core_ns']-z['kda_prepare_ns'])/1e6,moe_ms=z.get('moe_ns',0)/1e6,remaining_model_ms=(z['model_forward_ns']-z.get('kda_attention_ns',0)-z.get('moe_ns',0))/1e6,caller_cpu_ms=z['caller_cpu_ns']/1e6,runqueue_ms=z['caller_schedstat_delta'][1]/1e6,process_user_ms=z['cpu_user_s']*1000,process_system_ms=z['cpu_system_s']*1000,minor_faults=z['minor_faults'],major_faults=z['major_faults'],voluntary_switches=z['voluntary_switches'],involuntary_switches=z['involuntary_switches'])
  for m in ['moe_routed','moe_router','moe_topk','moe_shared']:partition[m+'_ms']=z.get(m+'_ns',0)/1e6
  for key,value in partition.items():totals[key]+=value
  modes[(mode,z.get('batch_size'),z['tokens'])]+=1
  phaserows.append(dict(measurement=row['measurement'],case=row['case'],rep=row['rep'],label=row['label'],mode=mode,batch_size=z.get('batch_size'),tokens=z['tokens'],**partition))
 c.update(totals);c['forward_geometries']=json.dumps([[*k,n] for k,n in sorted(modes.items())]);c['http_outside_forward_ms']=c['elapsed_ms']-totals['model_forward_ms'];cohorts.append(c)
export('requests.csv',raw);export('cohorts.csv',cohorts);export('forwards.csv',phaserows)
groups=collections.defaultdict(dict)
for row in status['rows']:groups[(row['case'],row['rep'])][row['label']]=row
cohortmap={z['measurement']:z for z in cohorts};pairs=[];contrasts=[];agreement=[]
for (case,rep),d in sorted(groups.items()):
 if set(d)!= {'baseline_A','baseline_B','optimized'}:continue
 a=cohortmap[d['baseline_A']['measurement']];b=cohortmap[d['baseline_B']['measurement']];o=cohortmap[d['optimized']['measurement']]
 pair=dict(case=case,rep=rep)
 for m in ['ttft_ms','tpot_ms','e2e_ms','elapsed_ms']:
  if any(x[m] is None for x in [a,b,o]):continue
  base=(a[m]+b[m])/2;pair[m+'_baseline']=base;pair[m+'_optimized']=o[m];pair[m+'_ratio']=base/o[m];pair[m+'_AA_ratio']=a[m]/b[m]
 pairs.append(pair)
 for m in metrics+['http_outside_forward_ms']:
  base=(a[m]+b[m])/2
  contrasts.append(dict(case=case,rep=rep,phase=m,baseline_A=a[m],baseline_B=b[m],baseline_mean=base,optimized=o[m],optimized_minus_baseline=o[m]-base,AA_abs_difference=abs(a[m]-b[m])))
 amap={r['request']:r for r in d['baseline_A']['requests']};bmap={r['request']:r for r in d['baseline_B']['requests']};omap={r['request']:r for r in d['optimized']['requests']}
 for n in amap:
  agreement.append(dict(case=case,rep=rep,request=n,AA_equal=amap[n]['output_ids']==bmap[n]['output_ids'],A_optimized_equal=amap[n]['output_ids']==omap[n]['output_ids'],B_optimized_equal=bmap[n]['output_ids']==omap[n]['output_ids']))
export('paired.csv',pairs);export('stage_contrasts.csv',contrasts);export('output_agreement.csv',agreement)
modegroups=collections.defaultdict(list)
for z in phaserows:modegroups[(z['measurement'],z['mode'])].append(z)
modecontrasts=[]
for (case,rep),d in sorted(groups.items()):
 if set(d)!= {'baseline_A','baseline_B','optimized'}:continue
 for mode in ['prefill','decode']:
  data={label:modegroups.get((row['measurement'],mode),[]) for label,row in d.items()}
  for metric in metrics:
   values={label:sum(z[metric] for z in zs) for label,zs in data.items()}
   base=(values['baseline_A']+values['baseline_B'])/2
   modecontrasts.append(dict(case=case,rep=rep,mode=mode,phase=metric,baseline_A=values['baseline_A'],baseline_B=values['baseline_B'],baseline_mean=base,optimized=values['optimized'],optimized_minus_baseline=values['optimized']-base,AA_abs_difference=abs(values['baseline_A']-values['baseline_B'])))
export('prefill_decode_contrasts.csv',modecontrasts)
casegroups=collections.defaultdict(list)
for r in pairs:casegroups[r['case']].append(r)
summary=[]
for case,rows in sorted(casegroups.items()):
 z=dict(case=case,rounds=len(rows),metrics={})
 for m in ['ttft_ms','tpot_ms','e2e_ms','elapsed_ms']:
  rs=[r[m+'_ratio'] for r in rows if m+'_ratio' in r];aas=[r[m+'_AA_ratio'] for r in rows if m+'_AA_ratio' in r]
  z['metrics'][m]=dict(baseline_median_ms=statistics.median(r[m+'_baseline'] for r in rows),optimized_median_ms=statistics.median(r[m+'_optimized'] for r in rows),paired_median_ratio=statistics.median(rs),ratios=rs,AA_ratios=aas)
 summary.append(z)
analysis=dict(complete=status['complete'],utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=digest(P),completed_cohorts=len(status['rows']),expected_cohorts=len(plan['order']),complete_triplets=len(pairs),original=dict(cells=len(oldrows),e2e_GM=gm([z['e2e_ms_ratio'] for z in oldrows]),ttft_GM=gm([z['ttft_ms_ratio'] for z in oldrows]),tpot_GM=gm([z['tpot_ms_ratio'] for z in oldrows]),e2e_median_ratio=statistics.median(z['e2e_ms_ratio'] for z in oldrows),receipts=receipts),cases=summary,output_checks=agreement,scope=plan['scope'])
(O/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
text=['# 原负面workload的同模型复现','',f'更新{analysis["utc"]}；完成cohorts {len(status["rows"])}/{len(plan["order"])}，完整A/A/A-B三元组{len(pairs)}，campaign complete={status["complete"]}。','', '原口径复算：21case×3process，每个cohort内取request latency median，再对63个baseline/optimized比值取几何平均。E2E GM0.9747949726515697×，原始63行及hash保留。原实验是两个variant分开启动的server，相隔约一个完整campaign；本复现保持原token IDs/output/cohort形状，并在同一已加载模型中交叉切换旧binary。','', '|原case|轮次|baseline E2E ms|optimized E2E ms|配对E2E比值|逐轮A/B|逐轮A/A|','|---|---:|---:|---:|---:|---|---|']
for z in summary:
 m=z['metrics']['e2e_ms'];text.append(f'|{z["case"]}|{z["rounds"]}|{m["baseline_median_ms"]:.3f}|{m["optimized_median_ms"]:.3f}|{m["paired_median_ratio"]:.5f}|'+', '.join(f'{r:.5f}' for r in m['ratios'])+'|'+', '.join(f'{r:.5f}' for r in m['AA_ratios'])+'|')
text+=['','按cohort计算完整forward之排他分区：KDA core、KDA preparation、其余KDA attention、MoE、其余model。这五项之和等于forward。MoE routed/router/topk/shared是MoE内部嵌套细分，不与MoE相加。每组optimized减baseline均值和同路径A/A绝对差均在stage_contrasts.csv；实际prefill/decode batch/tokens在forwards.csv和原profile。HTTP减forward之差包含queue、sampling与通信等，不能直接命名为其中某一个成本。','', f'输出比较{len(agreement)}组，A/A差异{sum(not r["AA_equal"] for r in agreement)}，A/optimized差异{sum(not r["A_optimized_equal"] for r in agreement)}。','', '证据必须满足可重复阶段delta及针对该阶段的反向干预，才赋予根因。未完成轮次不纳入配对；本组包括原128K及长输出，但每case只有一个同进程A/A/A-B轮次，并未重跑全部原21case。故本报告不自动把全矩阵0.975×写成已被解释。']
(O/'REPORT.md').write_text('\n'.join(text)+'\n')
print('MATCHED ANALYSIS',len(status['rows']),len(pairs),status['complete'],flush=True)
for z in summary:print(z['case'],z['metrics']['e2e_ms'],flush=True)
