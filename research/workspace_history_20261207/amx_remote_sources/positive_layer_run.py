from pathlib import Path
import datetime,hashlib,json,os,subprocess
assert Path('/.dockerenv').exists();root=Path('/workspace');out=root/'reports/kda_system/complete_layer/positive';out.mkdir(parents=True,exist_ok=True);sha=hashlib.sha256((root/'research/kda_system/positive_layer_worker.py').read_bytes()).hexdigest();commands=[]
for cores in [32,48,64,80,96]:
 for rep in range(3):
  dest=out/f'c{cores}_r{rep}.json';cmd=['python','research/kda_system/positive_layer_worker.py','--cores',str(cores),'--rep',str(rep),'--output',str(dest)];commands.append({'cores':cores,'rep':rep,'output':str(dest.relative_to(root)),'command':cmd})
plan={'complete':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'worker_source_sha256':sha,'commands':commands,'windows':7,'candidate':'Original fixed C32/SIMD policy, unchanged by new timings','baseline':'Best of materialized C16/C32/C64 and SIMD, same AMX-capable runtime and all non-KDA operations identical'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');manifest={'complete':False,'runs':[]}
for row in commands:
 env=os.environ.copy();env.update(LD_PRELOAD='',SGLANG_USE_CPU_ENGINE='1')
 for k in ['ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA']:env.pop(k,None)
 log=root/Path(row['output']).with_suffix('.log');print('FULL LAYER GRID',row['cores'],row['rep'],flush=True)
 with log.open('w') as f:code=subprocess.call(row['command'],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
 manifest['runs'].append({**row,'exit_code':code,'log':str(log.relative_to(root))});(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
 result=json.loads((root/row['output']).read_text());assert result['complete'] and result['worker_source_sha256']==sha
manifest.update(complete=True,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
