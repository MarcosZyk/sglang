"""Read-only campaign observer; its outputs are separate from formal experiment data."""
from pathlib import Path
import argparse,datetime,hashlib,json,math,os,re,statistics,time
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/kda_system/experiment_followup_20261106';OUT.mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=float,default=30);args=p.parse_args()
def read(path):
 try:return json.loads(path.read_text())
 except (FileNotFoundError,json.JSONDecodeError):return None
def gm(xs):return math.exp(statistics.mean(math.log(x) for x in xs)) if xs else None
def collect():
 now=datetime.datetime.now(datetime.timezone.utc);a3b=ROOT/'reports/servegen_evaluation/a3b';status=read(a3b/'campaign_status.json') or {};pipeline=read(a3b.parent/'pipeline_status.json') or {};plan=read(a3b/'plan.json');active=status.get('active');receipts=[];cells={};errors=[];agreement=[]
 expected_sha=hashlib.sha256((a3b/'plan.json').read_bytes()).hexdigest()
 for p in sorted(a3b.glob('*_main.json')):
  j=read(p)
  if not j or j.get('plan_sha256')!=expected_sha:continue
  if not j.get('complete'):continue
  receipts.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),rep=j['rep'],variant=j['variant'],cores=j['cores'],rows=len(j['rows'])))
  errors.extend(j.get('errors',[]))
  for row in j['rows']:cells.setdefault((j['cores'],j['rep'],row['case_id']),{})[j['variant']]=row
 rows=[]
 for (cores,rep,case),d in sorted(cells.items()):
  if set(d)!={'baseline','optimized'}:continue
  metrics={};matches={q['request_id']:q for q in d['optimized']['requests']}
  for q in d['baseline']['requests']:
   other=matches[q['request_id']];agreement.append(dict(cores=cores,rep=rep,case=case,request=q['request_id'],same_output_ids=q['output_ids']==other['output_ids']))
  for metric in ['ttft_ms','e2e_ms','tpot_ms']:
   base=[q[metric] for q in d['baseline']['requests'] if q.get(metric) is not None];opt=[q[metric] for q in d['optimized']['requests'] if q.get(metric) is not None]
   if base and opt:metrics[metric]=dict(baseline_median_ms=statistics.median(base),optimized_median_ms=statistics.median(opt),speedup=statistics.median(base)/statistics.median(opt))
  rows.append(dict(cores=cores,rep=rep,case=case,metrics=metrics))
 aggregates={m:dict(paired_case_process_cells=sum(m in z['metrics'] for z in rows),GM=gm([z['metrics'][m]['speedup'] for z in rows if m in z['metrics']])) for m in ['ttft_ms','e2e_ms','tpot_ms']}
 casegroups={}
 for row in rows:casegroups.setdefault(row['case'],[]).append(row)
 case_summary=[]
 for case,zs in casegroups.items():
  rec=dict(case=case,matched_reps=len(zs),metrics={})
  for m in aggregates:
   vals=[z['metrics'][m]['speedup'] for z in zs if m in z['metrics']]
   if vals:rec['metrics'][m]=dict(median_ratio=statistics.median(vals),ratios=vals,range=[min(vals),max(vals)],all_1_30=len(vals)==3 and min(vals)>=1.30)
  case_summary.append(rec)
 active_progress=None
 if active:
  raw=read(a3b/(active['tag']+'_'+active['stages'][0]+'.json'));p=a3b/(active['tag']+'_server.log')
  tail=''
  if p.exists():
   with p.open('rb') as f:f.seek(max(0,p.stat().st_size-24000));tail=f.read().decode(errors='replace')
  batches=re.findall(r'\[(.*?)\] Prefill batch,.*?#new-token: (\d+).*?#pending-token: (\d+)',tail)
  active_progress=dict(tag=active['tag'],completed_case_rows=len(raw.get('rows',[])) if raw else 0,errors=raw.get('errors',[]) if raw else [],receipt_complete=raw.get('complete',False) if raw else False,last_log_line=tail.splitlines()[-1] if tail.splitlines() else None,last_log_mtime_utc=datetime.datetime.fromtimestamp(p.stat().st_mtime,datetime.timezone.utc).isoformat() if p.exists() else None,last_prefill=dict(timestamp=batches[-1][0],new_tokens=int(batches[-1][1]),pending_tokens=int(batches[-1][2])) if batches else None)
 result=dict(observer_pid=os.getpid(),utc=now.isoformat(),a3b_complete=status.get('complete',False),a3b_finished_configurations=len(status.get('configs',[])),a3b_campaign_error=status.get('error'),pipeline_complete=pipeline.get('complete',False),pipeline_stage=pipeline.get('active_stage'),pipeline_error=pipeline.get('error'),active=active_progress,paired_finalized_main_summary=aggregates,per_case=case_summary,paired_main_rows=rows,receipts=receipts,output_agreement=dict(pairs=len(agreement),divergences=sum(not z['same_output_ids'] for z in agreement)),errors=errors,scope='Finalized, matching-plan main servers only. Incomplete active server progress is monitored separately and never enters ratios. Observational analysis does not replace formal reports or change benchmark execution.')
 return result
previous=None
while True:
 result=collect();tmp=OUT/'watch_status.tmp';tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(OUT/'watch_status.json')
 signature=(result['a3b_finished_configurations'],result['pipeline_stage'],json.dumps(result['active'],sort_keys=True),len(result['receipts']))
 if signature!=previous:
  with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps({k:result[k] for k in ['utc','a3b_complete','a3b_finished_configurations','pipeline_stage','pipeline_complete','active','paired_finalized_main_summary','output_agreement']})+'\n')
  print('EXPERIMENT WATCH',result['utc'],'finalized configurations',result['a3b_finished_configurations'],'active',result['active']['tag'] if result['active'] else result['pipeline_stage'],flush=True);previous=signature
 if not args.watch or result['pipeline_complete']:break
 time.sleep(args.interval)
