"""Thread-identity evidence, separate from latency profiling."""
from pathlib import Path
import argparse,datetime,json,os,time,hashlib
assert Path('/.dockerenv').exists()
p=argparse.ArgumentParser();p.add_argument('--pool',action='store_true');a=p.parse_args()
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_num_threads(64);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
R=Path('/workspace');torch.ops.load_library(str(R/'.cache/torch_extensions/kda_flow/kda_flow.so'));verify(64,cpus)
x=torch.load(R/'reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt',weights_only=True)
q,k,v,g,b=[x[n][:1].contiguous() for n in ['q','k','v','g','beta']];state=x['pool'].clone();idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,1],dtype=torch.int32)
if a.pool:torch.ops.kda_flow.mapping_pool(8)
def ids():return sorted(int(p.name) for p in Path('/proc/self/task').iterdir())
rows=[]
for i in range(3):
 torch.ops.kda_flow.mapping(64);before=ids()
 if a.pool:torch.ops.kda_flow.decode_pool(q,k,v,g,b,state,idx,cu,128,8,0)
 else:torch.ops.kda_flow.decode(q,k,v,g,b,state,idx,cu,128,8,0)
 time.sleep(.02);middle=ids();torch.ops.kda_flow.mapping(64);after=ids()
 rows.append(dict(before=before,after_short=middle,after_full=after,retired_in_short=sorted(set(before)-set(middle)),new_in_full=sorted(set(after)-set(before))))
out=R/'reports/kda_system/flow_exploration_20261110'/('pool_thread_lifecycle.json' if a.pool else 'omp_thread_lifecycle.json')
out.write_text(json.dumps(dict(complete=True,pool=a.pool,rows=rows,library_sha256=hashlib.sha256((R/'.cache/torch_extensions/kda_flow/kda_flow.so').read_bytes()).hexdigest(),scope='3 diagnostic64→8→64 thread-ID snapshots with20ms exit-settling wait; not latency results'),indent=2)+'\n')
print([(len(z['before']),len(z['after_short']),len(z['after_full']),len(z['retired_in_short']),len(z['new_in_full'])) for z in rows])
