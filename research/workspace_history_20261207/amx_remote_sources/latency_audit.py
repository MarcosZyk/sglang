"""Verify each exported latency against its original JSON timing observation."""
from pathlib import Path
import csv,hashlib,json,math,statistics
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system';e=json.loads((r/'system_evaluation.json').read_text());checks=[];cache={}
def check(name,condition):assert condition,name;checks.append(name)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def original(row):
 source=row['source']
 if source not in cache:
  p=root/source;x=json.loads(p.read_text());assert x['complete'];assert sha(p)==e['input_hashes'][source]
  cache[source]=(x,{(z['case'],z.get('heads',96)):z for z in x['rows']})
 x,lookup=cache[source]
 assert x['cores']==int(row['cores']) and x['rep']==int(row['rep']) and x.get('isa','default')==row['isa']
 return lookup[row['case'],int(row['heads'])]['variants'][row['variant']]
windows=0;medians=0;window_keys=set();median_keys=set()
with (r/'primary_latency_windows.csv').open(newline='') as f:
 for row in csv.DictReader(f):
  v=original(row);win=int(row['window_index']);assert float(row['latency_ms'])==v['windows_ms'][win]
  key=(row['source'],row['case'],row['heads'],row['variant'],win);assert key not in window_keys;window_keys.add(key);windows+=1
with (r/'primary_latency_medians.csv').open(newline='') as f:
 for row in csv.DictReader(f):
  v=original(row);assert float(row['median_ms'])==v['median_ms']==statistics.median(v['windows_ms'])
  assert float(row['min_window_ms'])==min(v['windows_ms']) and float(row['max_window_ms'])==max(v['windows_ms'])
  key=(row['source'],row['case'],row['heads'],row['variant']);assert key not in median_keys;median_keys.add(key);medians+=1
check('all 63 original benchmark processes represented',len(cache)==63)
check('exact original latency observations',windows==e['raw_latency_export']['windows']==73227)
check('exact original process medians',medians==e['raw_latency_export']['medians']==10461)
check('seven original windows for each process/variant cell',windows==7*medians)
check('same observation count as balanced experiment audit',windows==json.loads((r/'balanced_audit.json').read_text())['timing_observations'])
# Check every core/layer aggregate against independently recomputed original medians.
s=json.loads((r/'balanced_summary.json').read_text())
gm=lambda values:math.exp(statistics.mean(math.log(x) for x in values))
for row in e['transfer_latency']:
 c=row['cores'];co=[z for z in s['head_shape_rows'] if z['cores']==c and z['heads']==96 and z['case']!='replayed_decode_b4']
 la=[z for z in s['complete_layer_rows'] if z['cores']==c and z['case']!='replayed_decode_b4']
 cand=gm([statistics.median(v['core_policy_ms'] for v in z['replicates']) for z in co])
 ctrl=gm([statistics.median(v['core_policy_ms']*v['core_speedup'] for v in z['replicates']) for z in co])
 lcand=gm([statistics.median(v['policy_ms'] for v in z['replicates']) for z in la]);lctrl=gm([statistics.median(v['best_control_ms'] for v in z['replicates']) for z in la])
 for key,value in [('core_policy_gm_ms',cand),('core_controls_gm_ms',ctrl),('layer_policy_gm_ms',lcand),('layer_controls_gm_ms',lctrl)]:check('measured transfer latency '+str(c)+key,math.isclose(row[key],value,rel_tol=1e-12))
for path in ['paper/generated/evaluation_latency_tables.tex','paper/generated/evaluation_heads_latency.pdf','paper/generated/scaling_diagnostic_table.tex','paper/generated/scaling_diagnostic_phases.tex']:
 check('rendered absolute-latency evidence '+path,(root/path).stat().st_size>100)
diag=json.loads((r/'scaling_diagnostic/audit.json').read_text());ds=json.loads((r/'scaling_diagnostic/summary.json').read_text())
check('30 separate completed diagnostic processes',diag['complete'] and ds['complete'] and diag['processes']==30)
for path,digest in diag['input_hashes'].items():check('diagnostic frozen evidence '+path,sha(root/path)==digest)
check('14400 separate plain diagnostic timings',diag['plain_timing_observations']==ds['plain_timing_observations']==14400)
check('1680 separate instrumented windows',diag['instrumented_windows']==ds['instrumented_windows']==1680)
for case,expected in [('large_observation',[32,48,48,48,96]),('four_requests',[32,48,64,77,96])]:
 actual=[next(z['active_callbacks'] for z in ds['phase_rows'] if z['case']==case and z['heads']==96 and z['cores']==c and z['isa']=='default' and z['mode']=='direct64') for c in [32,48,64,80,96]]
 check('measured active callback staircase '+case,actual==expected)
result={'complete':True,'checks':checks,'check_count':len(checks),'exact_primary_windows':windows,'exact_primary_medians':medians,'primary_processes':63,'separate_diagnostic_processes':30,'separate_plain_diagnostic_observations':14400,'separate_profile_windows':1680,
 'hashes':{str(p.relative_to(root)):sha(p) for p in [r/'primary_latency_windows.csv',r/'primary_latency_medians.csv',r/'system_evaluation.json',r/'scaling_diagnostic/summary.json',root/'paper/main.pdf']},
 'scope':'Original latency exports, raw-derived core/layer aggregates, distinct posthoc scaling evidence and actual callback assignment. No new hardware bottleneck or full-model SLO inference.'}
(r/'latency_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print('LATENCY AUDIT PASSED',windows,'original windows;',medians,'original medians; 30 separate diagnostic processes')
