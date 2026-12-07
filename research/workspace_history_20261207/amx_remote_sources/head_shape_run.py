"""Frozen primary local-head/core grid; no inferred TP degree."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,subprocess
assert Path('/.dockerenv').exists();root=Path('/workspace');out=root/'reports/kda_system/head_shape';out.mkdir(exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');args=p.parse_args()
commands=[]
for cores in ([32] if args.pilot else [32,48,64,80,96]):
 for rep in range(1 if args.pilot else 3):
  for isa in (['default'] if args.pilot else ['default','avx512']):
   dest=out/(('pilot_' if args.pilot else '')+f'c{cores}_{isa}_r{rep}.json')
   cmd=['python','research/kda_system/head_shape_worker.py','--cores',str(cores),'--rep',str(rep),'--isa',isa,'--output',str(dest)]
   if args.pilot:cmd.append('--pilot')
   commands.append({'cores':cores,'rep':rep,'isa':isa,'output':str(dest.relative_to(root)),'command':cmd})
sha=hashlib.sha256((root/'research/kda_system/head_shape_worker.py').read_bytes()).hexdigest();prefix='pilot_' if args.pilot else ''
plan={'complete':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cores':[32,48,64,80,96],'heads':[12,24,48,96],'head_selection':'First H contiguous native trained heads; shape probes, not separate smaller trained models','windows':7,'process_replicates':3,'candidate':'Direct C64 outgoing; complete-core policy C32 and SIMD for append <=16 fixed before new grid','commands':commands,'worker_source_sha256':sha,'runtime':'LD_PRELOAD cleared uniformly to use PyTorch libgomp; first-touch under balanced OMP_PLACES, OMP_PROC_BIND=true, PASSIVE wait. Historical timings are not matched comparisons.'}
(out/(prefix+'plan.json')).write_text(json.dumps(plan,indent=2)+'\n');manifest={'complete':False,'runs':[]}
for row in commands:
 env=os.environ.copy();env['LD_PRELOAD']='';env['SGLANG_USE_CPU_ENGINE']='1'
 for k in ['ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA']:env.pop(k,None)
 if row['isa']=='avx512':env.update(ONEDNN_MAX_CPU_ISA='AVX512_CORE_BF16',DNNL_MAX_CPU_ISA='AVX512_CORE_BF16')
 log=root/Path(row['output']).with_suffix('.log');print('PRIMARY GRID',row['cores'],row['rep'],row['isa'],flush=True)
 with log.open('w') as f:code=subprocess.call(row['command'],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT)
 manifest['runs'].append({**row,'exit_code':code,'log':str(log.relative_to(root))});(out/(prefix+'manifest.json')).write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
 result=json.loads((root/row['output']).read_text());assert result['complete'] and result['worker_source_sha256']==sha
manifest.update(complete=True,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());(out/(prefix+'manifest.json')).write_text(json.dumps(manifest,indent=2)+'\n')
