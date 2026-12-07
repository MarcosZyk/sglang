"""Freeze/run bounded model-guided CPU controls sequentially inside Docker."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/mechanism_model';r.mkdir(exist_ok=True)
worker=root/'research/kda_system/mechanism_model_worker.py';env=os.environ.copy();env.update(LD_PRELOAD='',PYTHONUNBUFFERED='1',MAX_JOBS='2');env.pop('ONEDNN_MAX_CPU_ISA',None);env.pop('DNNL_MAX_CPU_ISA',None)
commands=[{'cores':c,'rep':rep,'output':f'reports/kda_system/mechanism_model/c{c}_r{rep}.json'} for rep in range(3) for c in ([32,48,64,80,96] if rep%2==0 else [96,80,64,48,32])]
plan={'complete':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'classification':'Fresh controlled verification after formulating the mechanism model; primary kernel/results unchanged','cores':[32,48,64,80,96],'heads':[24,96],'cases':['large_observation','four_requests'],'chunks':[16,32,64],'replicates':3,'windows':15,'commands':commands,'worker_source_sha256':hashlib.sha256(worker.read_bytes()).hexdigest(),'predictions':['At fixed chunk/orientation, direct W construction removes 8*L*Dk logical temporary read/write bytes, but conversion/shuffle/cache effects can offset this saving.','Canonical destination and fused weighted-key construction are different interventions; the new same-direction control isolates the latter.','Existing OpenMP callback counts should equal ceil(B*H/ceil(B*H/P)); this predicts plateau groups without assuming a bandwidth bottleneck.','Full-core state gathering can offset outgoing gains; model does not predict universal 1.30x gains or GPU/CPU parity.'],'controls':'Mode0 source copy, mode5 materializes only FP32 W then optimized pack_b, mode3 original materialized/transposed control. All share Scratch, runtime, precision, inputs, state reset and warmup.','scope':'Structural GPU model remains uncalibrated; CPU controls measure local outgoing stage, not serving SLO or complete core speedup.'}
(r/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
subprocess.run(['python','research/kda_system/build_mechanism_control.py'],cwd=root,env=env,check=True)
manifest={'complete':False,'runs':[],'worker_source_sha256':plan['worker_source_sha256']}
for row in commands:
    path=root/row['output'];log=path.with_suffix('.log')
    if path.exists():
        existing=json.loads(path.read_text());assert existing['complete'] and existing['worker_source_sha256']==plan['worker_source_sha256'];code=0
    else:
        with log.open('w') as f:code=subprocess.call(['python',str(worker),'--cores',str(row['cores']),'--rep',str(row['rep']),'--output',str(path)],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
    manifest['runs'].append({**row,'code':code,'log':str(log.relative_to(root))});(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
    print('MODEL CONTROL PROCESS',len(manifest['runs']),'/15',row['cores'],row['rep'],flush=True)
manifest['complete']=True;(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('MECHANISM CONTROL STUDY COMPLETE',flush=True)
