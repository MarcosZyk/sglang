"""Audit all new records and export raw latency, exact denominators and policy regret."""
from pathlib import Path
import csv,hashlib,json,math,statistics
assert Path('/.dockerenv').exists()
from optimality_common import ROOT,REPORT,GRID,choose,predict
root=ROOT;r=REPORT;inputs={};checks=0
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):
 global checks
 x=json.loads(p.read_text());assert x['complete'],p;inputs[str(p.relative_to(root))]=sha(p);checks+=1;return x
for name in ['manifest','supplement_manifest','layer_manifest','lean_manifest','validation','policy','build']:load(r/f'{name}.json')
policy=load(r/'policy.json');build=load(r/'build.json');assert sha(root/'research/kda_system/optimality_common.py')==policy['model_sha256']
for path,digest in build['hashes'].items():assert sha(root/path)==digest
for path,digest in policy['input_hashes'].items():assert sha(root/path)==digest
runs={};windows=[];medians=[]
for phase in ['calibration','evaluation','core','cap','factorial','layer','lean']:
 for P in ([32,64,96] if phase=='layer' else [32,48,64,80,96]):
  for rep in range(3):
   data=load(r/f'{phase}_c{P}_r{rep}.json');assert data['ld_preload']=='';assert data['affinity']['domain_counts']==[sum(1 for i in range(P) if i%3==a) for a in range(3)]
   runs[phase,P,rep]={(row['case'],row['heads']):row for row in data['rows']}
   for row in data['rows']:
    if phase in ['evaluation','core','cap','factorial','lean']:
     assert data['policy_sha256']==sha(r/'policy.json');assert tuple([row['selected']['chunk'],row['selected']['rows']])==choose(policy,P,row['lengths'],row['heads'])
    expected_windows=3 if phase=='layer' else 7
    assert len(row['orders'])==expected_windows
    for name,value in row['variants'].items():
     assert len(value['windows_ms'])==expected_windows and value['median_ms']==statistics.median(value['windows_ms']);assert all(t>0 and math.isfinite(t) for t in value['windows_ms'])
     e=row['checks'][name];assert e['untouched'] if 'untouched' in e else e['untouched_slot']
     for component,err in e.items():
      if isinstance(err,dict):assert err['finite'] and err['normalized_rms']<.02
     for i,t in enumerate(value['windows_ms']):windows.append({'phase':phase,'cores':P,'rep':rep,'case':row['case'],'heads':row['heads'],'variant':name,'window':i,'latency_ms':t})
     medians.append({'phase':phase,'cores':P,'rep':rep,'case':row['case'],'heads':row['heads'],'variant':name,'latency_ms':value['median_ms']});checks+=1
    for order in row['orders']:assert sorted(order)==sorted(row['variants'])
def gm(x):return math.exp(statistics.mean(math.log(v) for v in x))
def med(x):return statistics.median(x)
def timings(phase,P,rep,key):return {k:v['median_ms'] for k,v in runs[phase,P,rep][key]['variants'].items()}
rows=[];residuals=[]
for P in [32,48,64,80,96]:
 for key,row in runs['evaluation',P,0].items():
  native=row['classification']=='trained image activation';selected=row['selected']['variant'];reps=[]
  for rep in range(3):
   ts=timings('evaluation',P,rep,key);control=[(t,k) for k,t in ts.items() if k.startswith('old_')]
   if native:control += [(t,'cap:'+k) for k,t in timings('cap',P,rep,key).items() if k.startswith('cap_direct') or k.startswith('cap_mat')]
   cpu,winner=min(control);amx=min(ts[k] for k in ts if k.startswith('old_mat') or k.startswith('old_direct'));oracle,oracle_name=min((t,k) for k,t in ts.items() if k.startswith('grid_'))
   v={'rep':rep,'policy_ms':ts[selected],'old_direct64_ms':ts['old_direct64'],'new_fixed64_ms':ts['grid_C64_V128'],'CPU_ms':cpu,'CPU_winner':winner,'CPU_controls':len(control),'AMX_envelope_ms':amx,'oracle_ms':oracle,'oracle_variant':oracle_name,'CPU_speedup':cpu/ts[selected],'old_direct64_speedup':ts['old_direct64']/ts[selected],'fixed64_speedup':ts['old_direct64']/ts['grid_C64_V128'],'regret':ts[selected]/oracle}
   assert v['CPU_controls']==(16 if native else 10);reps.append(v)
  for C,V in GRID:
   pred=predict(policy,P,row['lengths'],key[1],C,V);actual=med(timings('evaluation',P,rep,key)[f'grid_C{C}_V{V}'] for rep in range(3));residuals.append({'case':key[0],'heads':key[1],'cores':P,'chunk':C,'rows':V,'predicted_ms':pred,'actual_ms':actual,'APE_percent':abs(pred-actual)/actual*100,'native':native})
  rows.append({'case':key[0],'heads':key[1],'cores':P,'lengths':row['lengths'],'native':native,'selected':selected,'replicates':reps,'CPU_speedup':med(z['CPU_speedup'] for z in reps),'old_direct64_speedup':med(z['old_direct64_speedup'] for z in reps),'fixed64_speedup':med(z['fixed64_speedup'] for z in reps),'regret':med(z['regret'] for z in reps),'policy_ms':med(z['policy_ms'] for z in reps),'CPU_ms':med(z['CPU_ms'] for z in reps),'robust_1_30':min(z['CPU_speedup'] for z in reps)>=1.3})
native=[z for z in rows if z['native']];stress=[z for z in rows if not z['native']];assert len(native)==140 and len(stress)==100
factorial=[]
for P in [32,48,64,80,96]:
 for key in runs['factorial',P,0]:
  ts=[timings('factorial',P,rep,key) for rep in range(3)]
  lat={name:med(t[name] for t in ts) for name in ts[0]};ratio=lambda a,b:med(t[a]/t[b] for t in ts)
  factorial.append({'case':key[0],'heads':key[1],'cores':P,'latency_ms':lat,'individual_speedups':{'scratch':ratio('components_0','components_16'),'transpose':ratio('components_0','components_4'),'pair':ratio('components_0','components_8'),'combined':ratio('components_0','components_28')},'conditional_speedups':{'scratch':ratio('components_12','components_28'),'transpose':ratio('components_24','components_28'),'pair':ratio('components_20','components_28')},'W_delta':{'W_when_D_materialized':ratio('factor_WD','factor_D'),'W_when_D_direct':ratio('factor_W','components_0'),'D_when_W_materialized':ratio('factor_WD','factor_W'),'D_when_W_direct':ratio('factor_D','components_0'),'joint':ratio('factor_WD','components_0')}})
core=[];layer=[]
for phase,out in [('core',core),('layer',layer)]:
 for P in ([32,64,96] if phase=='layer' else [32,48,64,80,96]):
  for key,row in runs[phase,P,0].items():
   ts=[timings(phase,P,rep,key) for rep in range(3)];new='core_grid_C32' if phase=='core' else 'new_core32';old='core_original' if phase=='core' else 'old_policy';controls=['core_materialized16','core_materialized32','core_materialized64','core_simd','core_original'] if phase=='core' else ['mat16','mat32','mat64','simd','old_policy']
   reps=[{'rep':rep,'new_ms':t[new],'old_ms':t[old],'control_ms':min(t[k] for k in controls),'speedup_old':t[old]/t[new],'speedup_controls':min(t[k] for k in controls)/t[new]} for rep,t in enumerate(ts)]
   out.append({'case':key[0],'heads':key[1],'cores':P,'lengths':row['lengths'],'replicates':reps,'new_ms':med(z['new_ms'] for z in reps),'old_ms':med(z['old_ms'] for z in reps),'speedup_old':med(z['speedup_old'] for z in reps),'speedup_controls':med(z['speedup_controls'] for z in reps),'latency_ms':{k:med(t[k] for t in ts) for k in ts[0]},'ranges_ms':{k:[min(t[k] for t in ts),max(t[k] for t in ts)] for k in ts[0]}})
assert len(core)==40
lean=[]
for P in [32,48,64,80,96]:
 for key,row in runs['lean',P,0].items():
  reps=[]
  for rep in range(3):
   t=timings('lean',P,rep,key);baseline,winner=min((v,k) for k,v in t.items() if k.startswith('lean_C'))
   reps.append({'rep':rep,'generic_lean_ms':baseline,'generic_lean_winner':winner,'selected_ms':t['selected'],'speedup':baseline/t['selected']})
  lean.append({'case':key[0],'heads':key[1],'cores':P,'replicates':reps,'generic_lean_ms':med(z['generic_lean_ms'] for z in reps),'selected_ms':med(z['selected_ms'] for z in reps),'speedup':med(z['speedup'] for z in reps),'robust_1_30':min(z['speedup'] for z in reps)>=1.3})
assert len(lean)==140
lean_stats={'GM':gm(z['speedup'] for z in lean),'range':[min(z['speedup'] for z in lean),max(z['speedup'] for z in lean)],'robust_1_30':sum(z['robust_1_30'] for z in lean),'regressions':sum(z['speedup']<1 for z in lean),'scope':'Same fresh process; best of all 16 generic-lean chunk/value-row controls; selected policy is unchanged.'}
stats=lambda cells:{'cells':len(cells),'CPU_speedup_GM':gm(z['CPU_speedup'] for z in cells),'CPU_speedup_range':[min(z['CPU_speedup'] for z in cells),max(z['CPU_speedup'] for z in cells)],'old_direct64_speedup_GM':gm(z['old_direct64_speedup'] for z in cells),'fixed64_speedup_GM':gm(z['fixed64_speedup'] for z in cells),'robust_1_30':sum(z['robust_1_30'] for z in cells),'regret_median':med(z['regret'] for z in cells),'regret_p95':sorted(z['regret'] for z in cells)[math.ceil(.95*len(cells))-1],'regret_max':max(z['regret'] for z in cells),'regressions':sum(z['CPU_speedup']<1 for z in cells)}
summary={'complete':True,'new_campaign':True,'input_hashes':inputs,'window_count':len(windows),'median_count':len(medians),'native':stats(native),'stress':stats(stress),'rows':rows,'factorial':factorial,'core':core,'layer':layer,'generic_lean':lean_stats,'generic_lean_rows':lean,'model_prediction':{'native_median_APE_percent':med(z['APE_percent'] for z in residuals if z['native']),'stress_median_APE_percent':med(z['APE_percent'] for z in residuals if not z['native']),'all_p95_APE_percent':sorted(z['APE_percent'] for z in residuals)[math.ceil(.95*len(residuals))-1]},'control_sets':{'native_CPU_envelope':['uncapped old direct16/32/64','uncapped old materialized16/32/64','uncapped FP32_16/32/64','SIMD','capped direct16/32/64','capped materialized16/32/64'],'native_count':16,'stress_count':10,'policy_excluded_from_controls':True},'check_count':checks,'scope':'All 16 model-selected candidates are timed; measured grid oracle is evaluation only. Fresh controls and campaigns separated; core and layer do not substitute for outgoing gains.'}
(r/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for name,data in [('latency_windows',windows),('latency_medians',medians),('predictions',residuals)]:
 with (r/f'{name}.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(r/'audit.json').write_text(json.dumps({'complete':True,'checks':checks,'raw_windows':len(windows),'process_medians':len(medians),'summary_sha256':sha(r/'summary.json'),'policy_sha256':sha(r/'policy.json'),'analyzer_sha256':sha(Path(__file__)),'original_source_binary_unchanged':True},indent=2)+'\n')
print('MODEL SEARCH AUDITED',checks,'checks;',len(windows),'windows;',len(medians),'medians')
print('TRAINED IMAGE RESULTS',json.dumps(summary['native']));print('CORE RANGE',min(z['speedup_old'] for z in core),max(z['speedup_old'] for z in core));print('LAYER RANGE',min(z['speedup_old'] for z in layer),max(z['speedup_old'] for z in layer))
