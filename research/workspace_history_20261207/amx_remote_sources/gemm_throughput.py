from pathlib import Path
import os,time,json,statistics
assert Path('/.dockerenv').exists()
import torch
torch.set_num_interop_threads(1);torch.set_grad_enabled(False);rows=[]
for threads in [16,64]:
 os.sched_setaffinity(0,range(32,32+threads));torch.set_num_threads(threads)
 for M,N,K in [(512,12288,7168),(4096,4096,4096),(8192,8192,8192)]:
  torch.manual_seed(118);a=torch.randn(M,K,dtype=torch.bfloat16);b=torch.randn(K,N,dtype=torch.bfloat16);out=torch.empty(M,N,dtype=torch.bfloat16);torch.mm(a,b,out=out);times=[]
  for win in range(7):
   start=time.perf_counter_ns();torch.mm(a,b,out=out);times.append((time.perf_counter_ns()-start)*1e-9)
  sec=statistics.median(times);rows.append({'threads':threads,'M':M,'N':N,'K':K,'seconds':sec,'tflops':2*M*N*K/sec/1e12,'windows_seconds':times})
Path('/workspace/reports/kda_system/gemm_throughput.json').write_text(json.dumps({'complete':True,'rows':rows,'scope':'BF16 dense GEMM, allocated operands/output, torch.mm including internal packing. One process, 7 windows. No H20/GPU measurement, no power/cost or full-model inference comparison.'},indent=2)+'\n')
