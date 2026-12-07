"""Validate the optimized core through the installed SGLang wrapper in a new process."""
from pathlib import Path
import os,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace')
s=(root/'research/kda_system/sglang_adapter.py').read_text()
s=s.replace('/kda_system/kda_system.so','/kda_optimality/kda_optimality.so')
s=s.replace('torch.ops.kda_system.forward','torch.ops.kda_optimality.forward')
s=s.replace('cu.to(torch.int32).contiguous(),chunk,mode)','cu.to(torch.int32).contiguous(),chunk,mode,7)')
p=root/'research/kda_system/sglang_adapter_optimality.py';p.write_text(s)
t=(root/'research/kda_system/check_serving_semantics.py').read_text()
t=t.replace("os.sched_setaffinity(0,range(32,48));os.environ['OMP_NUM_THREADS']='16'","from balanced_affinity import configure\ncpus=configure(32)")
t=t.replace('torch.set_num_threads(16)','torch.set_num_threads(32)')
t=t.replace('from sglang_adapter import install,execute','from sglang_adapter_optimality import install,execute')
t=t.replace('torch.ops.kda_system.forward','torch.ops.kda_optimality.forward').replace(',C,8)',',C,8,7)')
t=t.replace('for C in [16,32,64]:','for C in [16,32,64,128]:')
t=t.replace('reports/kda_system/serving_semantics.json','reports/kda_system/optimality/serving_semantics.json')
t=t.replace('research/kda_system/kda_system.cpp','research/kda_system/kda_optimality.cpp')
t=t.replace('kernel=install();rows=[]','kernel=install();rows=[]\nfrom balanced_affinity import verify\nverify(32,cpus)')
p=root/'research/kda_system/check_serving_optimality.py';p.write_text(t)
env=os.environ.copy();env['LD_PRELOAD']=''
subprocess.run(['python',str(p)],cwd=root,env=env,check=True)
print('OPTIMIZED SGLANG WRAPPER VERIFIED; original adapter and serving container unchanged')
