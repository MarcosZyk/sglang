"""Audit model mechanisms and new controls; calibrate only against an older CPU campaign."""
from pathlib import Path
from collections import defaultdict
import csv,hashlib,json,math,statistics
import numpy as np
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/mechanism_model';g=root/'paper/generated';checks=[];hashes={}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
    x=json.loads(p.read_text());assert x['complete'],p;hashes[str(p.relative_to(root))]=sha(p);return x
def check(name,value):assert value,name;checks.append(name)
def med(v):return statistics.median(v)
plan=load(r/'plan.json');manifest=load(r/'manifest.json');build=load(r/'build.json')
check('15 completed new processes',len(manifest['runs'])==15)
check('frozen worker',sha(root/'research/kda_system/mechanism_model_worker.py')==plan['worker_source_sha256'])
check('unchanged published source',sha(root/'research/kda_system/kda_system.cpp')==build['published_source_sha256'])
runs={};observations=0;semantics=[]
for command in manifest['runs']:
    x=load(root/command['output']);runs[x['cores'],x['rep']]=x
    check('frozen control '+command['output'],x['control_source_sha256']==build['control_source_sha256'])
    check('worker provenance '+command['output'],x['worker_source_sha256']==plan['worker_source_sha256'])
    check('4 prescribed geometries '+command['output'],len(x['rows'])==4)
    check('cleared preload '+command['output'],x['ld_preload']=='')
    for row in x['rows']:
        for name,z in row['variants'].items():
            check('15 exact windows '+command['output']+row['case']+str(row['heads'])+name,len(z['windows_ms'])==15 and z['median_ms']==med(z['windows_ms']) and all(v>0 and math.isfinite(v) for v in z['windows_ms']));observations+=15
            e=row['checks'][name];check('native error '+name,e['finite'] and e['normalized_rms']<.02)
            if name.startswith('weighted_only_mat'):check('bitwise same-direction control '+name,e['bitwise_equal_to_direct'])
    semantics.extend(x['independent_semantic_checks'])
check('8100 new observations',observations==8100);check('12 FP64 tail checks',len(semantics)==12)
rows=[]
for case in plan['cases']:
    for H in plan['heads']:
        for c in plan['cores']:
            for C in plan['chunks']:
                rr=[]
                for rep in range(3):
                    row=next(z for z in runs[c,rep]['rows'] if z['case']==case and z['heads']==H);v=row['variants']
                    d=v[f'direct{C}']['median_ms'];w=v[f'weighted_only_mat{C}']['median_ms'];m=v[f'original_mat{C}']['median_ms']
                    rr.append({'rep':rep,'direct_ms':d,'weighted_only_mat_ms':w,'original_mat_ms':m,'weighted_only_speedup':w/d,'original_mat_speedup':m/d})
                rows.append({'case':case,'heads':H,'cores':c,'chunk':C,'lengths':row['lengths'],'batch':row['batch'],'replicates':rr,**{k:med(z[k] for z in rr) for k in rr[0] if k!='rep'}})
# Structural worker prediction uses every original instrumented window; it does not fit task counts.
ds=load(root/'reports/kda_system/scaling_diagnostic/summary.json');old={};assignments=0;wall_bound_checks=0
for c in plan['cores']:
    for rep in range(3):
        for isa in ['default','avx512']:
            x=load(root/f'reports/kda_system/scaling_diagnostic/c{c}_{isa}_r{rep}.json');old[c,rep,isa]=x
            for row in x['rows']:
                J=row['batch']*row['heads'];G=math.ceil(J/c);A=math.ceil(J/G);expected=[G]*(J//G)+([J%G] if J%G else [])
                for name,p in row['profiles'].items():
                    for win in p['windows']:
                        check('callback prediction '+str((c,rep,isa,row['case'],row['heads'],name,assignments)),win['active_callbacks']==A and sorted(win['task_counts'])==sorted(expected));assignments+=1
                        wall=max(z['callback_wall_ns'] for z in win['worker_rows'])/1e6
                        check('critical callback inside invocation',wall<=win['instrumented_wall_ms']+1e-6);wall_bound_checks+=1
check('1680 structural assignments',assignments==1680)
# Train one entry/clock correction and one composite work scale per core budget, using
# ONLY old diagnostic repetition 0, default ISA, direct/original modes. The new campaign
# provides held-out invocation latencies. Shapes are shared, so this is repetition/campaign
# transfer, not unseen-shape prediction or identification of separate hardware bandwidths.
calibration=[];predictions=[]
for c in plan['cores']:
    train=[]
    for row in old[c,0,'default']['rows']:
        J=row['batch']*row['heads'];G=math.ceil(J/c)
        for name in ['direct64','materialized64']:
            windows=row['profiles'][name]['windows']
            task=med(w['summed_task_ns']['task_wall']/J/1e6 for w in windows)
            alloc=med(sum(z['scratch_allocation_ns'] for z in w['worker_rows'])/w['active_callbacks']/1e6 for w in windows)
            train.append({'case':row['case'],'heads':row['heads'],'mode':name,'X_ms':alloc+G*task,'Y_ms':row['plain_variants'][name]['median_ms'],'task_ms':task,'allocation_ms':alloc,'grain':G})
    X=np.array([z['X_ms'] for z in train]);Y=np.array([z['Y_ms'] for z in train]);coef=np.linalg.lstsq(np.stack([np.ones(len(X)),X],axis=1),Y,rcond=None)[0]
    candidates=[(0.,max(0.,float(X@Y/(X@X)))),(max(0.,float(Y.mean())),0.)]
    if all(coef>=0):candidates.append(tuple(float(v) for v in coef))
    sigma,kappa=min(candidates,key=lambda z:float(np.square(Y-z[0]-z[1]*X).sum()))
    calibration.append({'cores':c,'entry_ms':sigma,'composite_work_scale':kappa,'training_rows':train,'training_source':f'reports/kda_system/scaling_diagnostic/c{c}_default_r0.json'})
    for z in train:
        new_name='direct64' if z['mode']=='direct64' else 'original_mat64'
        predicted=sigma+kappa*z['X_ms']
        for rep in range(3):
            row=next(v for v in runs[c,rep]['rows'] if v['case']==z['case'] and v['heads']==z['heads'])
            actual=row['variants'][new_name]['median_ms']
            predictions.append({'case':z['case'],'heads':z['heads'],'cores':c,'rep':rep,'variant':new_name,'predicted_ms':predicted,'actual_ms':actual,'absolute_percentage_error':abs(predicted-actual)/actual*100})
errors=[z['absolute_percentage_error'] for z in predictions]
calibration_scope='Old diagnostic repetition0 calibrates 10 nonnegative parameters (entry and composite work scale for each of 5 core budgets). New 15-process campaign supplies 120 independent process medians. Geometries are shared with calibration; no unseen-shape/GPU prediction, no separate bandwidth identification, no hardware-counter causation.'
fixed=[z for z in rows if z['chunk']==64];ratios=[z['weighted_only_speedup'] for z in fixed]
result={'complete':True,'input_hashes':hashes,'study_rows':rows,'new_observations':observations,'new_processes':15,'FP64_tail_checks':semantics,'worker_prediction_windows':assignments,'critical_callback_bounds':wall_bound_checks,'cpu_calibration':calibration,'cpu_predictions':predictions,'cpu_prediction_errors':{'process_medians':len(errors),'median_APE_percent':med(errors),'p95_APE_percent':float(np.quantile(errors,.95)),'max_APE_percent':max(errors)},'calibration_scope':calibration_scope,'C64_weighted_only_ratio_range':[min(ratios),max(ratios)],'C64_weighted_only_robust_positive_cells':sum(all(v['weighted_only_speedup']>1 for v in z['replicates']) for z in fixed),'scope':'GPU cost model is structural/uncalibrated. Current CPU operand/state choices tested; no new optimized candidate or primary performance claim. Logical representation bytes are not cache/DRAM traffic.'}
(r/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
with (r/'latency_medians.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['case','heads','cores','chunk','rep','direct_ms','weighted_only_mat_ms','original_mat_ms','weighted_only_speedup','original_mat_speedup'])
    for row in rows:
        for z in row['replicates']:w.writerow([row['case'],row['heads'],row['cores'],row['chunk']]+[z[k] for k in z])
with (r/'latency_windows.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['source','case','heads','cores','rep','variant','window','latency_ms'])
    for (c,rep),x in runs.items():
        for row in x['rows']:
            for name,z in row['variants'].items():
                for index,v in enumerate(z['windows_ms']):w.writerow([f'c{c}_r{rep}.json',row['case'],row['heads'],c,rep,name,index,v])
(g/'mechanism_model_macros.tex').write_text('\n'.join([f'\\newcommand{{\\ModelWeightMin}}{{{min(ratios):.3f}}}',f'\\newcommand{{\\ModelWeightMax}}{{{max(ratios):.3f}}}',f'\\newcommand{{\\ModelMedianAPE}}{{{med(errors):.1f}}}',f'\\newcommand{{\\ModelTailAPE}}{{{float(np.quantile(errors,.95)):.1f}}}'])+'\n')
tex=[r'\begin{center}\small',r'\begin{tabular}{lrrrrrr}\toprule',r'Workload & H & Cores & Direct ms & W-only Mat ms & Original Mat ms & W-only/Direct\\\midrule']
for row in fixed:
    label='B1/T1024' if row['case']=='large_observation' else 'B4/T256 each'
    tex.append(f'{label} & {row["heads"]} & {row["cores"]} & {row["direct_ms"]:.3f} & {row["weighted_only_mat_ms"]:.3f} & {row["original_mat_ms"]:.3f} & {row["weighted_only_speedup"]:.3f}'+r'\\')
tex += [r'\bottomrule\end{tabular}\end{center}'];(g/'mechanism_model_table.tex').write_text('\n'.join(tex)+'\n')
report=['# GPU/AMX mechanism model verification','',result['scope'],'','## Fresh same-direction control','',f'15 new processes, {observations} original timing windows, C16/32/64, 32/48/64/80/96 balanced cores. Mode5 changes only weighted-key materialization/packing; Delta gather, canonical state, BRGEMM direction, scratch and precision match mode0.',f'C64 cell-median ratio range: {min(ratios):.4f}–{max(ratios):.4f}; all-replicate positive cells: {result["C64_weighted_only_robust_positive_cells"]}/20. The larger original-Mat difference also contains Delta materialization, state access and GEMM orientation. It is not attributable solely to weighted-key fusion.','', '| Case | H | Cores | Direct ms | W-only Mat ms | Original Mat ms | W-only ratio |','|---|---:|---:|---:|---:|---:|---:|']
for row in fixed:report.append(f'| {row["case"]} | {row["heads"]} | {row["cores"]} | {row["direct_ms"]:.6f} | {row["weighted_only_mat_ms"]:.6f} | {row["original_mat_ms"]:.6f} | {row["weighted_only_speedup"]:.4f} |')
report+=['','## CPU structural and calibration checks',f'G=ceil(BH/P), A=ceil(BH/G) matches {assignments} instrumented callback-count/task-grain windows. All max-callback times lie within invocation wall time. This checks work assignment, not the cause of increased per-task latency.',calibration_scope,f'Prediction errors over {len(errors)} new process medians: median APE {med(errors):.2f}%, p95 {float(np.quantile(errors,.95)):.2f}%, worst {max(errors):.2f}%. These error summaries do not establish unseen-shape accuracy or serve as SLO measurements.','','## Logical transfer assumptions','A full FP32 weighted-key write+read contributes 8*m*Dk logical bytes for a full chunk; the actual padded pack reads C rows, giving 4*(m+C)*Dk for tails. Direct mode still stages odd rows: 8*floor(m/2)*Dk logical transient bytes before optimization by the compiler. All variants retain common zero fills and allocated scratch. These expressions count representation passes, not physical cache misses or DRAM traffic.','The materialized state transpose+restore pair costs 16*Dv*Dk logical bytes once per invocation/head, not per chunk. Full-core canonical incoming gather occurs every chunk. GPU fragments may transpose without that FP32 memory pair, but have register/shared-memory occupancy and layout costs.','','All raw new windows/medians, sources and numerical checks are retained. The primary source, binary and old benchmark observations are unchanged.']
(r/'RESULTS.md').write_text('\n'.join(report)+'\n')
(r/'audit.json').write_text(json.dumps({'complete':True,'check_count':len(checks),'checks':checks,'input_hashes':hashes,'new_observations':observations,'worker_prediction_windows':assignments,'cpu_calibration_scope':calibration_scope},indent=2)+'\n')
print('MECHANISM MODEL AUDITED',len(checks),'checks;',observations,'new observations;',assignments,'worker predictions')
print('W-only C64 range',min(ratios),max(ratios),'CPU prediction errors',result['cpu_prediction_errors'])
