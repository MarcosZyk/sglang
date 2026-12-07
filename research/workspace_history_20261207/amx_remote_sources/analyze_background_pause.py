from pathlib import Path
import json,csv,statistics,datetime,hashlib
assert Path('/.dockerenv').exists()
O=Path('/workspace/reports/kda_system/causal_diagnosis_20261109/background_pause_control');d=json.loads((O/'status.json').read_text());P=O/'plan.json';assert d['plan_sha256']==hashlib.sha256(P.read_bytes()).hexdigest()
rows=[];profiles=[]
for r in d['rows']:
 for name,x in r['medians'].items():rows.append(dict(cycle=r['seq']//3,seq=r['seq'],stage=r['stage'],length=r['length'],variant=name,**x))
 for x in r['profiles']:
  c=max(x['callbacks'],key=lambda z:z[0]);profiles.append(dict(cycle=r['seq']//3,stage=r['stage'],length=r['length'],flags=x['flags'],wall_ms=x['external_wall_ns']/1e6,critical_wall_ms=c[0]/1e6,critical_cpu_ms=c[16]/1e6,critical_offcpu_ms=(c[0]-c[16])/1e6,involuntary=int(c[27]),main_runqueue_ms=x['main_runqueue_ns']/1e6))
def med(xs):return statistics.median(xs)
summary=[]
for L in [1,1024,4096]:
 for name in ['baseline_A','baseline_B','optimized']:
  groups={s:[r for r in rows if r['length']==L and r['variant']==name and r['stage']==s] for s in ['active','paused','restored']}
  if not all(groups.values()):continue
  metrics={s:{k:med(x[k] for x in rs) for k in ['wall_ms','caller_cpu_ms','runqueue_ms']} for s,rs in groups.items()}
  by={s:{x['cycle']:x for x in rs} for s,rs in groups.items()};cycles=sorted(set.intersection(*(set(v) for v in by.values())))
  ratios=[by['active'][c]['wall_ms']/by['paused'][c]['wall_ms'] for c in cycles]
  summary.append(dict(length=L,variant=name,cycles=len(cycles),stages=metrics,active_over_paused=ratios,restored_over_paused=[by['restored'][c]['wall_ms']/by['paused'][c]['wall_ms'] for c in cycles]))
result=dict(complete=d['complete'],updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),worker_pid=d['pid'],core_budget=64,plan_sha256=d['plan_sha256'],rows=rows,profiles=profiles,summary=summary,scope='Three temporal A/B/A cycles in exactly one loaded benchmark worker, not three fresh processes. Pause only the old project amx-kimi-linear container; CPU masks, inputs, algorithms and model memory retained. The other amx-sglang server stays active. Changes are interference removal, not kernel-design gains.')
(O/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
with (O/'latency.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text=['# Background-server pause control','',f"Complete={d['complete']};3 A/B/A cycles; same benchmark PID={d['pid']};64 balanced cores;7 randomized windows per phase; original trained inputs and output/state equivalence.",'','Pause target: existing project container amx-kimi-linear, whose SGLang scheduler is pinned to CPU8. The benchmark master is also on CPU8. amx-sglang stays active. The driver restores amx-kimi-linear after every paused phase and has an EXIT trap.','','## Same unchanged baseline, raw milliseconds','','Values are medians across the three cycle-level window medians for baseline_A. Full A/A and optimized controls are exported to latency.csv.','','|Tokens|Server active ms|Server paused ms|Server restored ms|Active main runqueue ms|Paused main runqueue ms|Restored main runqueue ms|','|---:|---:|---:|---:|---:|---:|---:|']
for r in summary:
 if r['variant']!='baseline_A':continue
 m=r['stages'];text.append(f"|{r['length']}|{m['active']['wall_ms']:.4f}|{m['paused']['wall_ms']:.4f}|{m['restored']['wall_ms']:.4f}|{m['active']['runqueue_ms']:.4f}|{m['paused']['runqueue_ms']:.4f}|{m['restored']['runqueue_ms']:.4f}|")
text+=['','## All three within-cycle interventions','','|Tokens|Variant|Active / paused by cycle|Restored / paused by cycle|','|---:|---|---|---|']
for r in summary:text.append(f"|{r['length']}|{r['variant']}|"+', '.join(f'{x:.3f}' for x in r['active_over_paused'])+'|'+', '.join(f'{x:.3f}' for x in r['restored_over_paused'])+'|')
text+=['','## Interpretation','','The intervention removes tens of milliseconds of caller runqueue wait and restores them when the old server resumes, while useful CPU execution changes much less. This establishes a causal scheduling-interference contribution to these kernel-call latencies. Container affinity does not reserve CPU8. An OpenMP barrier propagates delay of the main worker into the full call; attributing that wall-time tail to whichever arithmetic stage overlaps it is incorrect.','','This does not prove that the entire original full-model0.974795 ratio is caused by one process. Full-model A/B must be repeated with the overlap removed before claiming the architectural effect. Earlier wall-time scaling and scratch effects measured with the background active are confounded; they remain useful diagnostic observations but are not clean estimates of intrinsic AMX scaling. No cache-miss attribution is made.','','The temporary pause preserves the old service and its resident model. The originals, failed-start affinity receipt, source/trace/binary hashes, phase windows, per-thread clocks and all A/A controls are retained.']
(O/'REPORT.md').write_text('\n'.join(text)+'\n');print('BACKGROUND PAUSE ANALYSIS',d['complete'],len(d['rows']),'case-phase cells')
