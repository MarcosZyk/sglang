from pathlib import Path
import json,csv,statistics,hashlib,datetime
assert Path('/.dockerenv').exists()
O=Path('/workspace/reports/kda_system/clean_diagnosis_20261109/output_reuse');P=O/'plan.json'
if not P.exists():print('OUTPUT STUDY WAITING');raise SystemExit(0)
ph=hashlib.sha256(P.read_bytes()).hexdigest();groups={};samples=[];receipts=[];med=statistics.median
for p in sorted(O.glob('c*_r*.json')):
 d=json.loads(p.read_text())
 if not d.get('complete'):continue
 assert d['plan_sha256']==ph;receipts.append(dict(file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 for r in d['rows']:
  assert r['bitwise_fresh_and_continued']
  vals={n:{k:med(w['variants'][n][k] for w in r['windows']) for k in r['windows'][0]['variants'][n]} for n in r['windows'][0]['variants']}
  groups.setdefault((d['cores'],r['case']),[]).append(dict(rep=d['rep'],values=vals,setup_ms=r['output_buffer_setup_ms'],buffer_bytes=r['output_buffer_bytes']))
  for w in r['windows']:
   for n,v in w['variants'].items():samples.append(dict(cores=d['cores'],rep=d['rep'],case=r['case'],window=w['window'],variant=n,**v))
summary=[]
for (c,case),rs in sorted(groups.items()):
 vals={n:{k:med(r['values'][n][k] for r in rs) for k in rs[0]['values'][n]} for n in rs[0]['values']}
 contrast={}
 for label,left,right in [('original_AA','original_A','original_B'),('source_AA','source_zero_A','source_zero_B'),('original_over_source','original_A','source_zero_A'),('source_over_empty','source_zero_A','producer_writes'),('original_over_empty','original_A','producer_writes'),('original_over_reuse','original_A','caller_output'),('source_over_reuse','source_zero_A','caller_output')]:
  ratios=[r['values'][left]['wall_ms']/r['values'][right]['wall_ms'] for r in rs];contrast[label]=dict(median_ratio=med(ratios),process_ratios=ratios)
 summary.append(dict(cores=c,case=case,processes=len(rs),values=vals,contrasts=contrast,output_setup_ms=[r['setup_ms'] for r in rs],output_buffer_bytes=rs[0]['buffer_bytes']))
status=json.loads((O/'status.json').read_text());out=dict(complete=status.get('complete',False),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),summary=summary,receipts=receipts,scope='Complete-operator timings; output producer writes versus unconditional zeroing. No observer phase clocks in primary implementation. Same arithmetic and Scratch; source-copy and A/A controls retained. Faults are observed, not inferred.')
(O/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
if samples:
 with (O/'latency.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(samples[0]));w.writeheader();w.writerows(samples)
text=['# Output initialization causal control','',f"Complete={out['complete']}; {len(receipts)}/9 fresh processes.",'','Full original arithmetic, allocation and workspace preserved. Source-zero and producer-write variants differ only in unconditional output zeroing; invalid slots still produce zero output. Primary7 randomized clocks-off windows per process. Continued-state numerical results are bitwise identical.','', '|Cores|Case|Original ms|Source-zero ms|Producer-write ms|Paired source/producer ratios|Original A/A ratios|', '|---:|---|---:|---:|---:|---|---|']
for r in summary:
 v=r['values'];rat=lambda n:', '.join(f'{x:.3f}' for x in r['contrasts'][n]['process_ratios'])
 text.append(f"|{r['cores']}|{r['case']}|{v['original_A']['wall_ms']:.5f}|{v['source_zero_A']['wall_ms']:.5f}|{v['producer_writes']['wall_ms']:.5f}|{rat('source_over_empty')}|{rat('original_AA')}|")
text+=['','Raw windows preserve wall time, process CPU time, main runqueue wait, minor/major faults and context switches. Changes in aggregate worker CPU time cannot be read as critical-path wall latency. The source-copy control exposes compiler/address/dispatch changes; a speedup against it also needs comparison with the actual original baseline.']
(O/'REPORT.md').write_text('\n'.join(text)+'\n');print('OUTPUT INIT ANALYSIS',len(receipts),'processes',len(samples),'windows')
