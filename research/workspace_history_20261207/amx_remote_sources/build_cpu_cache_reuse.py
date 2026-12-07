"""Follow-up control eliminating duplicated short-row normalization."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/cpu_resources_20261109'
s=(R/'research/kda_system/kda_cpu_resources.cpp').read_text()
head=s[:s.index('// Experimental bridge specialization:')].replace('namespace kda_cpu_resources','namespace kda_cpu_cache_reuse')
body=s[s.index('std::tuple<at::Tensor,at::Tensor> short_forward'):s.index('TORCH_LIBRARY(kda_cpu_resources')]
body=body.replace('int64_t rows){','int64_t rows,int64_t grain){')
body=body.replace('at::parallel_for(0,N*H,0,','at::parallel_for(0,N*H,grain,')
body=body.replace('TORCH_CHECK(rows==16', 'TORCH_CHECK(grain>=0,"nonnegative grain");TORCH_CHECK(rows==16')
body=body.replace('alignas(64) float qn[D],kn[D],eg[D];','alignas(64) float qn[16*D],kn[16*D],eg[16*D];')
anchor='float* state=sp+(int64_t(ip[n])*H+h)*D*D;'
body=body.replace(anchor,anchor+"\n    for(int t=cp[n];t<cp[n+1];++t){int a=(t-cp[n])*D;norm_row(qn+a,kn+a,eg+a,qp+t*q.stride(0)+h*q.stride(1),kp+t*k.stride(0)+h*k.stride(1),gp+(int64_t(t)*H+h)*D);}")
old='norm_row(qn,kn,eg,qp+t*q.stride(0)+h*q.stride(1),kp+t*k.stride(0)+h*k.stride(1),gp+(int64_t(t)*H+h)*D);'
assert old in body
body=body.replace(old,'int a=(t-cp[n])*D;const float *qrow=qn+a,*krow=kn+a,*erow=eg+a;')
body=body.replace('_mm512_load_ps(eg+b*16)','_mm512_load_ps(erow+b*16)').replace('_mm512_load_ps(kn+b*16)','_mm512_load_ps(krow+b*16)').replace('_mm512_load_ps(qn+b*16)','_mm512_load_ps(qrow+b*16)')
body=body.replace('// repeat the shared O(D) normalization in exchange for state locality.','// reuse the token-normalization cache; shared O(T*D) math is computed once.')
tail='TORCH_LIBRARY(kda_cpu_cache_reuse,m){m.def("short(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) pool, Tensor idx, Tensor cu, int rows, int grain=0) -> (Tensor, Tensor(a!))");}\nTORCH_LIBRARY_IMPL(kda_cpu_cache_reuse,CPU,m){m.impl("short",short_forward);}}\n'
source=R/'research/kda_system/kda_cpu_cache_reuse.cpp';source.write_text(head+body+tail)
os.environ['MAX_JOBS']='1'
from torch.utils.cpp_extension import load
b=R/'.cache/torch_extensions/kda_cpu_cache_reuse';b.mkdir(parents=True,exist_ok=True)
load(name='kda_cpu_cache_reuse',sources=[str(source)],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
paths=[Path(__file__),source,b/'kda_cpu_cache_reuse.so']
(O/'reuse_build.json').write_text(json.dumps(dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(x.relative_to(R)):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths},scope='Numerical formulas and row/token ordering preserved; normalize each token once, store3*16*128 FP32 values in thread-local stack, then reuse across value row blocks. No change to existing kernel binaries or serving plugins.'),indent=2)+'\n')
print('CPU CACHE REUSE BUILT',flush=True)
