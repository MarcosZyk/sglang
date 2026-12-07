"""Freeze and run a separate posthoc 96-core diagnosis, sequentially in Docker."""
from pathlib import Path
import hashlib,json,os,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/scaling_diagnostic';r.mkdir(exist_ok=True)
worker=root/'research/kda_system/scaling_diagnostic_worker.py';builder=root/'research/kda_system/build_scaling_diagnostic.py'
env=os.environ.copy();env['LD_PRELOAD']='';env['PYTHONUNBUFFERED']='1';env['MAX_JOBS']='2'
subprocess.run(['python',str(builder)],cwd=root,env=env,check=True)
commands=[]
for rep in range(3):
 # Prespecified reversed core/ISA order in alternate repetitions to avoid fixed run-order confounding.
 for c in ([32,48,64,80,96] if rep%2==0 else [96,80,64,48,32]):
  for isa in (['default','avx512'] if rep%2==0 else ['avx512','default']):
   out=r/f'c{c}_{isa}_r{rep}.json';commands.append({'cores':c,'rep':rep,'isa':isa,'output':str(out.relative_to(root))})
plan={'complete':True,'classification':'Posthoc scaling investigation; new timing records are not pooled with the primary campaign',
 'cores':[32,48,64,80,96],'heads':[24,96],'cases':['large_observation','four_requests'],'replicates':3,'isas':['default','avx512'],
 'worker_source_sha256':hashlib.sha256(worker.read_bytes()).hexdigest(),'commands':commands,
 'questions':['Does absolute latency decrease even when speedup shrinks?','How many sequence/head callbacks execute at each nominal core count?','How do direct scan/gather, common zeroing/state work, allocation and materialized product-helper costs scale?'],
 'controls':'All plain outgoing C16/C32/C64 direct/materialized, uncapped FP32 and SIMD; profile fixed C64 direct/materialized. Same trained traces, reset, affinity and numerical gate as primary.',
 'confounds':'Instrumented work is not critical-path wall time; product_helper includes packing for materialized mode. No counters, cache/LFB traffic, frequency, power or exclusive-core guarantees.'}
(r/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
manifest={'complete':False,'worker_source_sha256':plan['worker_source_sha256'],'runs':[]}
for row in commands:
 current=env.copy();current.pop('ONEDNN_MAX_CPU_ISA',None);current.pop('DNNL_MAX_CPU_ISA',None)
 if row['isa']=='avx512':current['ONEDNN_MAX_CPU_ISA']='AVX512_CORE_BF16'
 output=root/row['output'];log=output.with_suffix('.log')
 cmd=['python',str(worker),'--cores',str(row['cores']),'--rep',str(row['rep']),'--isa',row['isa'],'--output',str(output)]
 with log.open('w') as f:code=subprocess.call(cmd,cwd=root,env=current,stdout=f,stderr=subprocess.STDOUT)
 manifest['runs'].append({**row,'code':code,'log':str(log.relative_to(root))});(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
 print('DIAGNOSTIC PROCESS',len(manifest['runs']),'/',len(commands),row['cores'],row['isa'],row['rep'],flush=True)
manifest['complete']=True;(r/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('POSTHOC SCALING DIAGNOSTIC COMPLETE: 30 processes')
