"""Analyze posthoc scaling separately from primary latency/speedup claims."""
from pathlib import Path
import csv,hashlib,json,math,statistics
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/scaling_diagnostic';g=root/'paper/generated';checks=[];hashes={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(name,value):assert value,name;checks.append(name)
def load(p):
 x=json.loads(p.read_text());check('complete '+str(p),x['complete']);hashes[str(p.relative_to(root))]=sha(p);return x
plan=load(r/'plan.json');manifest=load(r/'manifest.json');build=load(r/'build.json')
check('30 completed processes',len(plan['commands'])==len(manifest['runs'])==30)
check('frozen worker',sha(root/'research/kda_system/scaling_diagnostic_worker.py')==plan['worker_source_sha256'])
check('published source unchanged',sha(root/'research/kda_system/kda_system.cpp')==build['published_source_sha256'])
check('separate instrumentation source',sha(root/'research/kda_system/kda_scaling_diagnostic.cpp')==build['instrumented_source_sha256'])
from balanced_affinity import cpus_for
runs={};plain_count=0;profile_count=0
for cmd in plan['commands']:
 x=load(root/cmd['output']);runs[x['cores'],x['rep'],x['isa']]={ (z['case'],z['heads']):z for z in x['rows']}
 check('matched source '+cmd['output'],x['worker_source_sha256']==plan['worker_source_sha256'] and x['published_kernel_sha256']==build['published_source_sha256'] and x['instrumented_kernel_sha256']==build['instrumented_source_sha256'])
 check('uniform runtime '+cmd['output'],x['ld_preload']=='')
 check('balanced affinity '+cmd['output'],sorted(x['affinity']['worker_cpus'])==sorted(cpus_for(x['cores'])) and all(z==1 for z in x['affinity']['worker_affinity_counts']))
 for row in x['rows']:
  for name,z in row['plain_variants'].items():
   check('15 original windows '+cmd['output']+name,len(z['windows_ms'])==15 and all(math.isfinite(v) and v>0 for v in z['windows_ms']) and statistics.median(z['windows_ms'])==z['median_ms']);plain_count+=15
  for name,z in row['checks'].items():check('plain numerical '+cmd['output']+name,z['finite'] and z['normalized_rms']<.02)
  for name,p in row['profiles'].items():
   check('seven profile windows '+cmd['output']+name,len(p['windows'])==7)
   for w in p['windows']:
    check('complete head-task assignment '+cmd['output'],sum(w['task_counts'])==row['batch']*row['heads'] and len(w['task_counts'])==w['active_callbacks'])
    check('profile numerical '+cmd['output'],w['numerical']['finite'] and w['numerical']['normalized_rms']<.02)
    check('positive profile wall '+cmd['output'],w['instrumented_wall_ms']>0)
    check('valid phase accounting '+cmd['output'],w['summed_task_ns']['task_wall']>=sum(v for k,v in w['summed_task_ns'].items() if k!='task_wall'))
    profile_count+=1
rows=[]
for case in plan['cases']:
 for H in plan['heads']:
  for c in plan['cores']:
   reps=[]
   for rep in range(3):
    d=runs[c,rep,'default'][case,H]['plain_variants'];a=runs[c,rep,'avx512'][case,H]['plain_variants']
    same=min(d['materialized'+str(C)]['median_ms'] for C in [16,32,64]);cpu={name:v['median_ms'] for name,v in d.items() if not name.startswith('direct')};cpu.update({'capped_'+name:v['median_ms'] for name,v in a.items()});control=min(cpu,key=cpu.get)
    reps.append({'rep':rep,'direct64_ms':d['direct64']['median_ms'],'AMX_Mat_best_ms':same,'CPU_envelope_ms':cpu[control],'CPU_winner':control,'same_AMX_speedup':same/d['direct64']['median_ms'],'CPU_speedup':cpu[control]/d['direct64']['median_ms']})
   rows.append({'case':case,'heads':H,'cores':c,'replicates':reps,**{k:statistics.median(z[k] for z in reps) for k in ['direct64_ms','AMX_Mat_best_ms','CPU_envelope_ms','same_AMX_speedup','CPU_speedup']}})
profiles=[]
for case in plan['cases']:
 for H in plan['heads']:
  for c in plan['cores']:
   for isa in plan['isas']:
    for mode in ['direct64','materialized64']:
     reps=[]
     for rep in range(3):
      windows=runs[c,rep,isa][case,H]['profiles'][mode]['windows'];tasks=runs[c,rep,isa][case,H]['batch']*H
      counts={w['active_callbacks'] for w in windows};check('stable active callback count '+str((case,H,c,isa,rep,mode)),len(counts)==1)
      phases={key:statistics.median(w['summed_task_ns'][key]/tasks/1000 for w in windows) for key in windows[0]['summed_task_ns']}
      reps.append({'rep':rep,'active_callbacks':next(iter(counts)),'max_tasks_per_callback':max(max(w['task_counts']) for w in windows),
        'mean_phase_us_per_task':phases,'mean_allocation_us_per_callback':statistics.median(sum(v['scratch_allocation_ns'] for v in w['worker_rows'])/w['active_callbacks']/1000 for w in windows),
        'instrumented_wall_ms':statistics.median(w['instrumented_wall_ms'] for w in windows)})
     check('stable across process worker count '+str((case,H,c,isa,mode)),len({v['active_callbacks'] for v in reps})==1)
     profiles.append({'case':case,'heads':H,'cores':c,'isa':isa,'mode':mode,'active_callbacks':reps[0]['active_callbacks'],'max_tasks_per_callback':max(z['max_tasks_per_callback'] for z in reps),
        'phase_us_per_task':{k:statistics.median(v['mean_phase_us_per_task'][k] for v in reps) for k in reps[0]['mean_phase_us_per_task']},
        'allocation_us_per_callback':statistics.median(v['mean_allocation_us_per_callback'] for v in reps),'replicates':reps})
summary={'complete':True,'classification':plan['classification'],'input_hashes':hashes,'plain_rows':rows,'phase_rows':profiles,'plain_timing_observations':plain_count,'instrumented_windows':profile_count,
 'scope':'Posthoc frozen two-workload/two-head investigation over five balanced core budgets, three processes per ISA. New results remain separate. Phase values are summed elapsed task work divided by task count, not critical-path fractions. Instrumented wall times contain extra clocks/metrics. Materialized product helper includes BF16 conversion/packing. Allocation is per active callback and excludes destruction. No counter-based cache/LFB/bandwidth causation.'}
(r/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (r/'latency.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['case','heads','cores','rep','direct64_ms','AMX_Mat_best_ms','CPU_envelope_ms','CPU_winner','CPU_speedup'])
 for row in rows:
  for z in row['replicates']:w.writerow([row['case'],row['heads'],row['cores'],z['rep'],z['direct64_ms'],z['AMX_Mat_best_ms'],z['CPU_envelope_ms'],z['CPU_winner'],z['CPU_speedup']])
tex=[r'\begin{center}\small',r'\begin{tabular}{lrrrrrrr}\toprule',r'Workload & H & Cores & Direct64 ms & CPU ms & Active workers & Max heads/worker & Direct task $\mu$s\\\midrule']
for row in rows:
 pr=next(z for z in profiles if z['case']==row['case'] and z['heads']==row['heads'] and z['cores']==row['cores'] and z['isa']=='default' and z['mode']=='direct64')
 label='One large image' if row['case']=='large_observation' else 'Four requests'
 tex.append(f'{label} & {row["heads"]} & {row["cores"]} & {row["direct64_ms"]:.3f} & {row["CPU_envelope_ms"]:.3f} & {pr["active_callbacks"]} & {pr["max_tasks_per_callback"]} & {pr["phase_us_per_task"]["task_wall"]:.1f}'+r'\\')
tex += [r'\bottomrule\end{tabular}\end{center}']
(g/'scaling_diagnostic_table.tex').write_text('\n'.join(tex)+'\n')
phase_tex=[r'\begin{center}\small',r'\begin{tabular}{llrrrrrr}\toprule',r'Workload & Mode & Cores & Scan/gather & Decay & Product helper & Layout & Alloc./callback\\\midrule']
for row in profiles:
 if row['isa']!='default' or row['heads']!=96 or row['cores'] not in [32,96]:continue
 v=row['phase_us_per_task'];label='One image' if row['case']=='large_observation' else 'Four requests'
 phase_tex.append(f'{label} & {row["mode"]} & {row["cores"]} & {v["weighted_scan"]+v["delta_pack"]:.1f} & {v["state_decay"]:.1f} & {v["product_helper"]:.1f} & {v["state_layout"]:.1f} & {row["allocation_us_per_callback"]:.1f}'+r'\\')
phase_tex += [r'\bottomrule\end{tabular}\end{center}']
(g/'scaling_diagnostic_phases.tex').write_text('\n'.join(phase_tex)+'\n')
report=['# Posthoc investigation of 96-core scaling','',summary['scope'],'',
'The primary paper now reports absolute latency. This separate campaign checks scheduling and elapsed phase work; it does not replace the primary process ratios. It runs the unchanged published kernel with 3 warmups / 15 randomized windows and a separate instrumented fork with 3 warmups / 7 observed windows. Core and ISA order reverse in the second replicate.','',
'| workload | H | cores | Direct64 ms | AMX-Mat-best ms | CPU-envelope ms | active task workers | max heads/worker |','|---|---:|---:|---:|---:|---:|---:|---:|']
for row in rows:
 pr=next(z for z in profiles if z['case']==row['case'] and z['heads']==row['heads'] and z['cores']==row['cores'] and z['isa']=='default' and z['mode']=='direct64')
 report.append(f'| {row["case"]} | {row["heads"]} | {row["cores"]} | {row["direct64_ms"]:.4f} | {row["AMX_Mat_best_ms"]:.4f} | {row["CPU_envelope_ms"]:.4f} | {pr["active_callbacks"]} | {pr["max_tasks_per_callback"]} |')
report += ['', '## Fixed-C64 phase work (default AMX)','',
'Values below are median across process summaries, microseconds per sequence/head task. Materialized weighted_scan already gathers delta values; its product_helper includes packing. Direct delta_pack is a separate gather, so individual phase labels are not pure cross-mode compute comparisons. Allocation is microseconds per active callback, separate from per-task phases.','',
'| workload | H | cores | mode | zero fill / task | weighted scan / task | delta pack / task | decay / task | product helper / task | layout / task | allocation / callback |','|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|']
for row in profiles:
 if row['isa']!='default' or row['cores'] not in [32,96]:continue
 v=row['phase_us_per_task'];report.append(f'| {row["case"]} | {row["heads"]} | {row["cores"]} | {row["mode"]} | '+ ' | '.join(f'{v[k]:.2f}' for k in ['zero_fill','weighted_scan','delta_pack','state_decay','product_helper','state_layout'])+f' | {row["allocation_us_per_callback"]:.2f} |')
report += ['', '## Interpretation and next checks','',
'- The measured task partition confirms staircase scaling. With B1/H96, the active callback counts at 32/48/64/80/96 nominal workers are 32/48/48/48/96; at B4/H96 they are 32/48/64/77/96. B1/H24 never has more than 24 active head tasks. More nominal cores do not always create more useful parallelism.',
'- Absolute latency and the baseline-to-candidate gap must be read separately. Faster baseline scaling can narrow speedup while the candidate also becomes faster. Each workload and every core count above retains absolute timings and all replicate values.',
'- Materialized and direct implementations share allocation, initialization, decay, scheduling and release costs. The profile quantifies these elapsed costs but does not establish a critical-path fraction or prove a memory-hardware bottleneck. Direct gather/scan costs and materialized helper packing must be compared as complete producer paths.',
'- Future interventions: finer head/task scheduling at the staircase points; outgoing-only scratch reuse; locality-aware delta layout/gather; counters for load stalls/cache misses and bandwidth, plus frequency and independent-host checks. These are candidates for a controlled redesign, not implemented gains.']
(r/'RESULTS.md').write_text('\n'.join(report)+'\n')
(r/'audit.json').write_text(json.dumps({'complete':True,'check_count':len(checks),'checks':checks,'processes':30,'plain_timing_observations':plain_count,'instrumented_windows':profile_count,'input_hashes':hashes,'scope':summary['scope']},indent=2)+'\n')
print('SCALING DIAGNOSTIC AUDITED',len(checks),'checks;',plain_count,'plain timings;',profile_count,'profile windows')
for row in rows:
 if row['heads']==96 and row['cores'] in [32,96]:print(row)
