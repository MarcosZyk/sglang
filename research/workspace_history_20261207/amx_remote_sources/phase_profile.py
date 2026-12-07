from pathlib import Path
import os,time,json,statistics,hashlib
assert Path('/.dockerenv').exists()
import torch
torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_profile/kda_profile.so');r=Path('/workspace/reports/kda_system');x=torch.load('/workspace/.cache/kda_trained/traces/large_observation.pt',weights_only=True);rows=[]
for threads in [16,64]:
 os.sched_setaffinity(0,range(32,32+threads));torch.set_num_threads(threads)
 for mode in [0,3]:
  times=[];walls=[];pool=torch.zeros(2,96,128,128)
  for win in range(8):
   pool.zero_();start=time.perf_counter_ns();state,metrics=torch.ops.kda_profile.forward(x['normalized_k'],x['delta'],x['alpha'],pool,x['indices'],x['cu'],64,mode);wall=(time.perf_counter_ns()-start)/1e6
   assert torch.allclose(state[:1],x['oracle_state'],atol=.005,rtol=.02)
   if win:times.append(metrics.sum((0,1)).tolist());walls.append(wall)
  medians=[statistics.median(z[i] for z in times) for i in range(5)];rows.append({'threads':threads,'mode':mode,'median_wall_ms':statistics.median(walls),'summed_worker_ns':dict(zip(['weighted_operand','delta_pack','state_decay','brgemm','state_layout'],medians)),'windows':times})
(r/'phase_profile.json').write_text(json.dumps({'complete':True,'rows':rows,'source_sha256':hashlib.sha256(Path('research/kda_system/kda_profile.cpp').read_bytes()).hexdigest(),'scope':'Instrumented fork on trained image stage; CPU time summed across head tasks, excluding scratch allocation/release. Fractions describe accounted work, not critical-path wall time or hardware utilization.'},indent=2)+'\n')
