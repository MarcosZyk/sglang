from pathlib import Path
import json,csv,datetime,statistics,hashlib,math
assert Path('/.dockerenv').exists()
O=Path('/workspace/reports/kda_system/clean_diagnosis_20261109/thread_retry_ldclean');P=O/'plan.json'
if not P.exists():print('THREAD PROBE WAITING');raise SystemExit(0)
ph=hashlib.sha256(P.read_bytes()).hexdigest();rows=[];receipts=[];groups={};observer=[]
for p in sorted(O.glob('c*_r*.json')):
 d=json.loads(p.read_text())
 if not d.get('complete') or d['plan_sha256']!=ph:continue
 receipts.append(dict(path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 for r in d['rows']:
  for w in r['observer_windows']:
   observer.append(dict(cores=d['cores'],rep=d['rep'],length=r['length'],**w['ms']))
  for z in r['profiles']:
   cb=z['callbacks'];c=max(cb,key=lambda x:x[0]);main=[x for x in cb if x[12]==0];assert len(main)==1;m=main[0]
   row=dict(cores=d['cores'],rep=d['rep'],length=r['length'],flags=z['flags'],pair=z['pair'],external_wall_ms=z['external_wall_ns']/1e6,process_cpu_ms=z['process_cpu_ns']/1e6,caller_wall_ms=z['caller'][0]/1e6,caller_thread_cpu_ms=z['caller'][16]/1e6,main_runqueue_ms=z['main_schedstat_delta'][1]/1e6,critical_wall_ms=c[0]/1e6,critical_cpu_ms=c[16]/1e6,critical_offcpu_ms=(c[0]-c[16])/1e6,critical_cpu=int(c[14]),critical_task_lo=int(c[12]),critical_voluntary=int(c[26]),critical_involuntary=int(c[27]),main_callback_wall_ms=m[0]/1e6,main_callback_cpu_ms=m[16]/1e6,main_callback_offcpu_ms=(m[0]-m[16])/1e6,main_cpu=int(m[14]),main_voluntary=int(m[26]),main_involuntary=int(m[27]),callback_cpu_sum_ms=sum(x[16] for x in cb)/1e6,return_residual_ms=(z['caller'][0]-max(x[30] for x in cb))/1e6,start_spread_ms=(max(x[29] for x in cb)-min(x[29] for x in cb))/1e6,first_start_after_output_ms=(min(x[29] for x in cb)-z['caller'][1])/1e6,callback_cpu_phase_sum_ms=[sum(x[16+i] for x in cb)/1e6 for i in range(2,10)])
   rows.append(row);groups.setdefault((d['cores'],r['length'],z['flags']),[]).append(row)
def med(xs):return statistics.median(xs)
summaries=[]
for (c,L,f),rs in sorted(groups.items()):
 metrics={k:dict(median=med(x[k] for x in rs),min=min(x[k] for x in rs),max=max(x[k] for x in rs)) for k in ['external_wall_ms','critical_wall_ms','critical_cpu_ms','critical_offcpu_ms','main_runqueue_ms','main_callback_offcpu_ms','callback_cpu_sum_ms','return_residual_ms','start_spread_ms','first_start_after_output_ms']}
 summaries.append(dict(cores=c,length=L,flags=f,processes=len(set(x['rep'] for x in rs)),samples=len(rs),metrics=metrics,main_cpu_counts={str(cpu):sum(x['main_cpu']==cpu for x in rs) for cpu in set(x['main_cpu'] for x in rs)},critical_cpu_counts={str(cpu):sum(x['critical_cpu']==cpu for x in rs) for cpu in set(x['critical_cpu'] for x in rs)},large_offcpu_samples=sum(x['critical_offcpu_ms']>2 for x in rs),large_offcpu_with_involuntary=sum(x['critical_offcpu_ms']>2 and x['critical_involuntary']>0 for x in rs),cpu_phase_sum_ms=[med(x['callback_cpu_phase_sum_ms'][j] for x in rs) for j in range(8)]))
paired={}
for r in rows:paired.setdefault((r['cores'],r['rep'],r['length'],r['pair']),{})[r['flags']]=r
phase_pairs=[]
phase_names=['scratch_setup','normalize_zero','incoming','coefficients','solve_output','outgoing','short_recurrence','tile_release']
for (cores,rep,length,pair),v in sorted(paired.items()):
 if set(v)!={0,7}:continue
 ratios={k:(v[0][k]/v[7][k] if v[7][k] else None) for k in ['external_wall_ms','callback_cpu_sum_ms']}
 phase_pairs.append(dict(cores=cores,rep=rep,length=length,pair=pair,ratios=ratios,phases={n:dict(base_cpu_ms=v[0]['callback_cpu_phase_sum_ms'][j],opt_cpu_ms=v[7]['callback_cpu_phase_sum_ms'][j],ratio=v[0]['callback_cpu_phase_sum_ms'][j]/v[7]['callback_cpu_phase_sum_ms'][j] if v[7]['callback_cpu_phase_sum_ms'][j] else None) for j,n in enumerate(phase_names)}))
status=json.loads((O/'status.json').read_text());out=dict(cpu_phase_pairs=phase_pairs,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),complete=status.get('complete',False),processes=len(receipts),receipts=receipts,summary=summaries,rows=rows,observer=observer,scope='Wall time and per-thread CPU time measured within the same callback. Off-CPU time includes waiting or preemption. Involuntary switches and caller schedstat runqueue waits identify scheduling contributions. CPU phase medians are independent summaries; do not sum independent medians into a synthetic profile. No cache miss attribution.')
(O/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
if rows:
 with (O/'samples.csv').open('w') as f:
  fields=[k for k in rows[0] if k!='callback_cpu_phase_sum_ms'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:v for k,v in r.items() if k in fields} for r in rows)
text=['# Paired wall-clock and thread-CPU diagnosis','',f"Updated {out['updated_utc']}; {len(receipts)}/9 complete fresh processes; complete={out['complete']}.",'','|Cores|Length|Flags|Processes|Wall call ms|Critical wall ms|Critical CPU ms|Critical off-CPU ms|Caller runqueue ms|Large off-CPU calls with involuntary switch|','|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for r in summaries:
 m=r['metrics'];text.append(f"|{r['cores']}|{r['length']}|{r['flags']}|{r['processes']}|{m['external_wall_ms']['median']:.3f}|{m['critical_wall_ms']['median']:.3f}|{m['critical_cpu_ms']['median']:.3f}|{m['critical_offcpu_ms']['median']:.3f}|{m['main_runqueue_ms']['median']:.3f}|{r['large_offcpu_with_involuntary']}/{r['large_offcpu_samples']}|")
text+=['','CLOCK_THREAD_CPUTIME_ID counts execution by that same worker, unlike process CPU time which sums all concurrent workers. Each raw row retains the joint wall/CPU/switch observations; marginal medians in this table are not one invented sample. Timing data localizes an off-CPU component; a particular external process, cache hierarchy event, or scheduler setting needs its own intervention before attribution.','', 'Exact original baseline, source-copy clocks off/on and output/state validations are retained. Observer windows use original A/A controls; they are not a new operator speedup claim.']
(O/'REPORT.md').write_text('\n'.join(text)+'\n');print('THREAD CPU ANALYSIS',len(receipts),'processes',len(rows),'profiles')
