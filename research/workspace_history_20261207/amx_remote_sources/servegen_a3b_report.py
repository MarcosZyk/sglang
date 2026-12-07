"""Absolute full-model latency and output agreement; pilot remains diagnostic."""
from pathlib import Path
import collections,csv,hashlib,json,statistics,sys
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation/a3b';plan=json.loads((OUT/'plan.json').read_text());plan_sha=hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest()
files=[];audits=[];excluded=[]
for p in sorted(OUT.glob('*.json')):
 try:j=json.loads(p.read_text())
 except json.JSONDecodeError:continue
 if j.get('stage') not in ['pilot','main','scaling','arrivals']:continue
 if not j.get('complete'):
  excluded.append(dict(file=p.name,errors=j.get('errors',[])));continue
 assert j['plan_sha256']==plan_sha and j['scheduler_affinity']['complete'] and not j['errors']
 assert all(x==1 for x in j['scheduler_affinity']['worker_affinity_counts'])
 files.append((p,j));audits.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),cores=j['cores'],rep=j['rep'],variant=j['variant'],stage=j['stage']))
def export(name,rows):
 if not rows:return
 with (OUT/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def quantile(values,q):
 x=sorted(values);position=(len(x)-1)*q;lo=int(position);hi=min(lo+1,len(x)-1);return x[lo]+(position-lo)*(x[hi]-x[lo])
raw=[];cohorts=[];cellrows=collections.defaultdict(list);agreement=collections.defaultdict(dict)
seen=set()
for p,j in files:
 key=(j['cores'],j['rep'],j['variant'],j['stage'])
 if key in seen and j['stage']!='pilot':raise RuntimeError('Duplicate completed replicate must be adjudicated, not silently averaged: '+str(key))
 seen.add(key)
 for row in j['rows']:
  # Derive delivered-token spacing consistently from retained events, including
  # old preflights and a first response event containing multiple tokens.
  for request in row['requests']:
   events=request['token_events'];delta=events[-1]['completion_tokens']-events[0]['completion_tokens']
   request['tpot_ms']=None if len(events)<2 or delta<=0 else (events[-1]['elapsed_ms']-events[0]['elapsed_ms'])/delta
  summaries=dict(file=p.name,stage=j['stage'],cores=j['cores'],rep=j['rep'],variant=j['variant'],case=row['case_id'],family=row['family'],repeat=row.get('repeat',0),requests=len(row['requests']),elapsed_ms=row['elapsed_ms'],completed_qps=row['completed_qps'],output_tokens_per_s=row['output_tokens_per_s'],offered_qps=row.get('offered_qps',''),load_multiplier=row.get('load_multiplier',''))
  for metric in ['ttft_ms','scheduled_ttft_ms','tpot_ms','e2e_ms','scheduled_e2e_ms','release_jitter_ms']:
   vals=[r[metric] for r in row['requests'] if r[metric] is not None]
   for label,q in [('p50',.5),('p95',.95),('p99',.99)]:summaries[metric+'_'+label]=quantile(vals,q) if vals else ''
  cohorts.append(summaries);cellrows[(j['stage'],j['cores'],row['case_id'],j['variant'])].append(summaries)
  for r in row['requests']:
   src=r['source'] or {}
   raw.append(dict(file=p.name,stage=j['stage'],cores=j['cores'],rep=j['rep'],variant=j['variant'],case=row['case_id'],repeat=row.get('repeat',0),request_id=r['request_id'],source_request_id=src.get('request_id',''),source_category=src.get('category',''),source_rho=src.get('image_fraction',''),actual_model_input='text_ids',input_tokens=r['input_tokens'],output_tokens=r['actual_output_tokens'],scheduled_ms=r['scheduled_ms'],released_ms=r['released_ms'],completed_ms=r['completed_ms'],release_jitter_ms=r['release_jitter_ms'],ttft_ms=r['ttft_ms'],scheduled_ttft_ms=r['scheduled_ttft_ms'],tpot_ms=r['tpot_ms'],e2e_ms=r['e2e_ms'],scheduled_e2e_ms=r['scheduled_e2e_ms'],first_event_completion_tokens=r['first_event_completion_tokens'],retractions=r['meta_info'].get('num_retractions',0),cached_tokens=r['meta_info'].get('cached_tokens',0),prompt_sha256=r['prompt_sha256'],output_ids_sha256=r['output_ids_sha256']))
   agreement[(j['stage'],j['cores'],j['rep'],row['case_id'],row.get('repeat',0),r['request_id'])][j['variant']]=r
export('request_raw_latency.csv',raw);export('cohort_raw_latency.csv',cohorts)
aggregates=[]
for (stage,c,case,v),rows in sorted(cellrows.items()):
 reps=set(r['rep'] for r in rows);status='diagnostic' if stage=='pilot' or reps!={0,1,2} else 'three_processes'
 z=dict(stage=stage,cores=c,case=case,variant=v,processes=len(reps),status=status)
 for metric in ['elapsed_ms','completed_qps','output_tokens_per_s','ttft_ms_p50','ttft_ms_p95','e2e_ms_p50','e2e_ms_p95','tpot_ms_p50','scheduled_ttft_ms_p50','scheduled_e2e_ms_p50','scheduled_e2e_ms_p95']:
  vals=[r[metric] for r in rows if r[metric]!=''];z[metric]=statistics.median(vals) if vals else '';z[metric+'_min']=min(vals) if vals else '';z[metric+'_max']=max(vals) if vals else ''
 aggregates.append(z)
export('absolute_latency.csv',aggregates)
agreements=[]
for key,variants in agreement.items():
 if len(variants)!=2:continue
 b=variants['baseline'];o=variants['optimized'];assert b['prompt_sha256']==o['prompt_sha256'] and b['actual_output_tokens']==o['actual_output_tokens']
 length=b['actual_output_tokens'];first=next((i for i,(x,y) in enumerate(zip(b['output_ids'],o['output_ids'])) if x!=y),None)
 agreements.append(dict(stage=key[0],cores=key[1],rep=key[2],case=key[3],repeat=key[4],request_id=key[5],tokens=length,output_ids_equal=first is None,first_divergence_index=first if first is not None else '',prompt_sha256=b['prompt_sha256']))
export('output_agreement.csv',agreements)
counts={s:sum(j['stage']==s for _,j in files) for s in ['pilot','main','scaling','arrivals']};complete=counts['main']==6 and counts['scaling']==24 and counts['arrivals']==6
summary=dict(complete=complete,counts=counts,expected=dict(main=6,scaling=24,arrivals=6),confirmed_cells=sum(z['status']=='three_processes' for z in aggregates),requests=len(raw),paired_output_checks=len(agreements),output_divergences=sum(not z['output_ids_equal'] for z in agreements),audit=audits,excluded_incomplete_attempts=excluded,plan_sha256=plan_sha,boundaries=plan['boundaries'])
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['# Complete Kimi-Linear-48B-A3B SGLang evaluation','',f'Complete declared matrix: **{complete}**. Receipts: `{json.dumps(counts)}`.','',
'Complete 27-layer trained TEXT model, all 48B weights resident, approximately3B active parameters per token. Compare earlier C32/mode7 AMX core with optimized tune7; all other model operations and serving settings match. Both variants use AMX.','',
'The nine source-composition cases are **TEXT token-geometry replay**, replacing image budgets with text. They are not full VLM inference. Pure-text source memberships are separate. Native image-involved evidence comes from K3 complete-layer experiments.','',
'All measurements include the actual forced output budget. Prefix cache is disabled. Three fresh servers per variant; variant order is counterbalanced. Report raw milliseconds, delivered-token events, actual output IDs and all failed attempts. Offered simultaneous cohorts are distinct requests; cohort size does not assert actual scheduler batch membership.','',
'## Raw and aggregated artifacts','',
'- `request_raw_latency.csv`: every request, input/output counts, release jitter, TTFT, TPOT, E2E and hashes.','- `cohort_raw_latency.csv`: offered cohorts and chronological window throughput/empirical quantiles.','- `absolute_latency.csv`: three-process medians and process ranges; incomplete or pilot cells remain diagnostic.','- `output_agreement.csv`: matched baseline/optimized token IDs and first divergence, if any.','- `arrival_reference.json`: one fixed baseline capacity calibration reused across variants/replicates.','- `*_launch.json`, `*_scheduler_affinity.json`, `*_server.log`: source/kernel hashes, launch settings and actual scheduler OpenMP binding.','',
'Full model TTFT/E2E can be weakly improved or regress even with a faster kernel; report those outcomes. Forced continuation after EOS is a capacity control, not an answer-quality benchmark. Empirical p95/p99 from32 arrivals do not establish a production tail SLO.128K is controlled stress, not ServeGen natural text.','',
'## Current absolute latency','', '| Stage | Cores | Case | Variant | Processes | TTFT p50 (ms) | TPOT p50 (ms) | E2E p50 (ms) |','|---|---:|---|---|---:|---:|---:|---:|']
for z in aggregates:
 if z['stage']=='arrivals':continue
 def fmt(x):return f'{x:.3f}' if x!='' else 'n/a'
 lines.append(f'| {z["stage"]} | {z["cores"]} | {z["case"]} | {z["variant"]} | {z["processes"]} | {fmt(z["ttft_ms_p50"])} | {fmt(z["tpot_ms_p50"])} | {fmt(z["e2e_ms_p50"])} |')
if agreements:lines+=['',f'Paired exact output comparisons: {len(agreements)}; divergences: {summary["output_divergences"]}. This is diagnostic output agreement, not a task-quality suite.']
(OUT/'README.md').write_text('\n'.join(lines)+'\n')
try:
 sys.path.insert(0,str(ROOT/'.cache/vlm_trace_plot_packages'))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 plotrows=[z for z in aggregates if z['stage']!='pilot']
 if plotrows:
  names=plan['scaling_cases'];fig,axes=plt.subplots(len(names),2,figsize=(8.5,5.4),squeeze=False)
  for i,name in enumerate(names):
   for col,metric,title in [(0,'ttft_ms_p50','TTFT (ms)'),(1,'e2e_ms_p50','E2E (ms)')]:
    ax=axes[i,col]
    for variant,color in [('baseline','#4d6682'),('optimized','#d46533')]:
     vals=sorted([z for z in plotrows if z['case']==name and z['variant']==variant],key=lambda z:z['cores'])
     ax.plot([z['cores'] for z in vals],[z[metric] for z in vals],marker='o',color=color,label=variant)
     ax.fill_between([z['cores'] for z in vals],[z[metric+'_min'] for z in vals],[z[metric+'_max'] for z in vals],color=color,alpha=.12)
    ax.set_xticks([32,48,64,80,96]);ax.set_xlabel('Physical cores');ax.set_ylabel(title);ax.set_title(name.replace('_',' '),fontsize=8);ax.grid(alpha=.15);ax.legend(fontsize=7)
  fig.tight_layout();fig.savefig(OUT/'full_model_scaling.pdf');fig.savefig(OUT/'full_model_scaling.png',dpi=150);plt.close(fig)
except ImportError:pass
print('A3B REPORT',json.dumps({k:v for k,v in summary.items() if k in ['complete','counts','paired_output_checks','output_divergences']}),flush=True)
