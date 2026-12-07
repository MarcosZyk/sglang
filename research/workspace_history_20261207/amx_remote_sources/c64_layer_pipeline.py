"""Three matched full-layer C64 repetitions on the winning native B4 workload.
Main integrated policy is C32; this separate check avoids conflating its layer
result with the C64 isolated outgoing headline. No prior source/results change.
"""
from pathlib import Path
import hashlib,json,os,subprocess,time
assert Path('/.dockerenv').exists();root=Path('/workspace');base=root/'research/kda_system';r=root/'reports/kda_system';env=os.environ.copy();env['LD_PRELOAD']=''
for k in ['ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA']:env.pop(k,None)
s=(base/'positive_layer_worker.py').read_text();old="variants=[('policy',7,32),('materialized16',0,16),('materialized32',0,32),('materialized64',0,64),('simd',2,32)]";assert old in s;s=s.replace(old,"variants=[('direct64',8,64),('materialized64',0,64)]");(base/'c64_layer_worker.py').write_text(s)
s=(base/'positive_layer_run.py').read_text().replace('positive_layer_worker.py','c64_layer_worker.py').replace('reports/kda_system/complete_layer/positive','reports/kda_system/complete_layer/c64_confirm').replace('for cores in [32,48,64,80,96]:','for cores in [32]:').replace("'candidate':'Original fixed C32/SIMD policy, unchanged by new timings'","'candidate':'C64 canonical direct complete core; same C64 materialized control; fixed positive B4 workload, no shape tuning'");s=s.replace("'baseline':'Best of materialized C16/C32/C64 and SIMD, same AMX-capable runtime and all non-KDA operations identical'","'baseline':'Matched materialized C64 complete core; same chunk and identical non-KDA operations'");(base/'c64_layer_run.py').write_text(s)
ready=False
for _ in range(180):
 p=r/'complete_layer/positive/manifest.json'
 if p.exists() and json.loads(p.read_text()).get('complete') and all((r/'complete_layer'/f'profile_c{c}.json').exists() for c in [32,96]):ready=True;break
 time.sleep(10)
assert ready,'Positive follow-up/profile did not finish in bounded wait'
print('MATCHED C64 COMPLETE-LAYER CONFIRMATION',flush=True);subprocess.run(['python','research/kda_system/c64_layer_run.py'],cwd=root,env=env,check=True)
