from pathlib import Path
import json,hashlib,statistics,csv,datetime
assert Path('/.dockerenv').exists()
O=Path('/workspace/reports/kda_system/clean_diagnosis_20261109/workspace');P=O/'plan.json'
if not P.exists():print('WORKSPACE NOT FROZEN');raise SystemExit(0)
plan=json.loads(P.read_text());ph=hashlib.sha256(P.read_bytes()).hexdigest();samples=[];profiles=[];receipts=[];groups={};pg={}
med=statistics.median
for p in sorted(O.glob('c*_r*.json')):
 d=json.loads(p.read_text())
 if not d.get('complete'):continue
 assert d['plan_sha256']==ph;receipts.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 for r in d['rows']:
  assert r['bitwise_fresh_and_continued']
  values={name:dict(wall_ms=med(w['variants'][name]['wall_ms'] for w in r['windows']),cpu_ms=med(w['variants'][name]['process_cpu_ms'] for w in r['windows']),main_runqueue_ms=med(w['variants'][name]['main_runqueue_ms'] for w in r['windows'])) for name in r['windows'][0]['variants']}
  groups.setdefault((d['cores'],d['wait'],r['case']),[]).append(dict(rep=d['rep'],values=values))
  for w in r['windows']:
   for name,z in w['variants'].items():samples.append(dict(cores=d['cores'],wait=d['wait'],rep=d['rep'],case=r['case'],window=w['window'],variant=name,**z))
  for z in r['profiles']:
   active=z['callbacks'];critical=max(active,key=lambda x:x[0]);row=dict(cores=d['cores'],wait=d['wait'],rep=d['rep'],case=r['case'],profile_rep=z['rep'],variant=z['name'],external_wall_ms=z['wall_ns']/1e6,callback_count=len(active),caller_cpu_ms=z['caller'][16]/1e6,main_runqueue_ms=z['main_schedstat_delta'][1]/1e6,critical_wall_ms=critical[0]/1e6,critical_cpu_ms=critical[16]/1e6,critical_offcpu_ms=(critical[0]-critical[16])/1e6,setup_cpu_sum_ms=sum(x[18] for x in active)/1e6,recurrence_cpu_sum_ms=sum(x[24] for x in active)/1e6,total_callback_cpu_ms=sum(x[16] for x in active)/1e6,return_residual_ms=(z['caller'][0]-max(x[30] for x in active))/1e6)
   profiles.append(row);pg.setdefault((d['cores'],d['wait'],r['case'],z['name']),[]).append(row)
summary=[]
for (c,wait,case),rs in sorted(groups.items()):
 names=rs[0]['values'];values={n:{k:med(r['values'][n][k] for r in rs) for k in names[n]} for n in names}
 contrasts={}
 for n in names:
  ratios=[r['values']['source_full']['wall_ms']/r['values'][n]['wall_ms'] for r in rs]
  contrasts[n]=dict(same_source_full_over_variant=med(ratios),process_ratios=ratios)
 aa=[r['values']['original_A']['wall_ms']/r['values']['original_B']['wall_ms'] for r in rs]
 summary.append(dict(cores=c,wait=wait,case=case,processes=len(rs),values=values,contrasts=contrasts,AA_ratios=aa))
ps=[dict(cores=k[0],wait=k[1],case=k[2],variant=k[3],samples=len(rs),metrics={n:med(r[n] for r in rs) for n in rs[0] if n not in ['cores','wait','rep','case','profile_rep','variant']}) for k,rs in sorted(pg.items())]
status=json.loads((O/'status.json').read_text());out=dict(complete=status.get('complete',False),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),processes=len(receipts),summary=summary,profile_summary=ps,receipts=receipts,scope=plan['scope'])
(O/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
for name,rows in [('latency.csv',samples),('profiles.csv',profiles)]:
 if rows:
  with (O/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text=['# Workspace, scheduling and value partition controls','',f"Complete={out['complete']}; {len(receipts)}/18 fresh processes.",'','Each variant is compared in7 randomized clocks-off windows per process. Numbers below summarize3 process medians. State reset is outside windows; allocations and packing are inside. Profile timings are separate and include conditional observer clocks. Fresh-state and continued-state outputs are bitwise equal.','', '|Cores|Wait|Case|Original ms|Source full ms|Lean ms|Cached full ms|Lean parts2 ms|Lean parts4 ms|A/A ratios|', '|---:|---|---|---:|---:|---:|---:|---:|---:|---|']
for r in summary:
 v=r['values'];fmt=lambda n:f"{v[n]['wall_ms']:.5f}" if n in v else '—'
 text.append(f"|{r['cores']}|{r['wait']}|{r['case']}|{fmt('original_A')}|{fmt('source_full')}|{fmt('source_lean')}|{fmt('source_cached_full')}|{fmt('lean_parts2')}|{fmt('lean_parts4')}|{', '.join(f'{x:.3f}' for x in r['AA_ratios'])}|")
text+=['','Measured changes in setup CPU time and recurrence CPU time accompany the interventions. Lean workspace removes allocation/zero-initialization of unused arrays; cache reuse additionally moves initialization out of steady-state calls. Value partitions preserve the arithmetic/order for each output row and increase useful parallel tasks, at the cost of repeated normalization. Grain controls affect parallel dispatch, with no per-call OpenMP team resizing. These timings establish effects of those interventions; they do not measure cache misses or prove a specific L1/L2 bottleneck.','', 'All variant milliseconds and paired same-source ratios are in analysis.json and latency.csv. Joint per-profile wall/CPU/off-CPU and setup/recurrence costs are in profiles.csv.']
(O/'REPORT.md').write_text('\n'.join(text)+'\n');print('WORKSPACE ANALYSIS',len(receipts),'processes',len(samples),'windows')
