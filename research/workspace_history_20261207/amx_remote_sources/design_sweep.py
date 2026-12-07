from pathlib import Path
import os,json,random,time,statistics
assert Path('/.dockerenv').exists()
import torch
torch.set_num_interop_threads(1);torch.set_grad_enabled(False);torch.ops.load_library('/workspace/.cache/torch_extensions/kda_system/kda_system.so');rows=[]
for threads in [16,64]:
 os.sched_setaffinity(0,range(32,32+threads));torch.set_num_threads(threads)
 for T in [1,8,16,32,256,1024]:
  torch.manual_seed(90217+T);H=96;D=128;q=torch.randn(T,H,D,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1;g=-torch.rand(T,H,D)*(.05 if T!=1024 else 5);b=torch.rand(T,H);initial=torch.randn(2,H,D,D)*.02;pool=initial.clone();idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,T],dtype=torch.int32);times={};variants=[('simd',32,2),('amx16',16,0),('amx32',32,0),('amx64',64,0)]
  rng=random.Random(81+T)
  for win in range(15):
   order=list(variants);rng.shuffle(order)
   for name,C,mode in order:
    pool.copy_(initial);torch.ops.kda_system.forward(q,k,v,g,b,pool,idx,cu,C,mode);pool.copy_(initial);start=time.perf_counter_ns();torch.ops.kda_system.forward(q,k,v,g,b,pool,idx,cu,C,mode);times.setdefault(name,[]).append((time.perf_counter_ns()-start)/1e6)
  row={'threads':threads,'tokens':T,'median_ms':{n:statistics.median(v) for n,v in times.items()},'windows_ms':times};rows.append(row);print(row['threads'],T,row['median_ms'],flush=True)
Path('reports/kda_system/canonical_design_sweep.json').write_text(json.dumps({'complete':True,'scope':'Design-only fixed-seed phase crossover; not held-out evidence','rows':rows},indent=2)+'\n')
