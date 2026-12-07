from pathlib import Path
import os
assert Path('/.dockerenv').exists()
s=Path('/workspace/research/kda_system/kda_system.cpp').read_text();prefix=s[:s.index('using Result=')];fun=s[s.index('at::Tensor update('):s.index('TORCH_LIBRARY(kda_system,')]
fun=fun.replace('at::Tensor update(', 'std::tuple<at::Tensor,at::Tensor> profile(')
fun=fun.replace('auto kp=k.data_ptr<float>()', 'auto times=at::zeros({N,H,5},states.options().dtype(at::kDouble));auto timesptr=times.data_ptr<double>();auto kp=k.data_ptr<float>()')
fun=fun.replace('float* state=sp+', 'double* measured=timesptr+task*5;double tlayout=stamp();float* state=sp+')
fun=fun.replace('for(int start=cp[n];', 'measured[4]+=stamp()-tlayout;\n   for(int start=cp[n];',1)
fun=fun.replace('for(int j=m-1;j>=0;', 'double t0=stamp();\n    for(int j=m-1;j>=0;',1)
fun=fun.replace('if(mode==0 || mode==4){\n     alignas(64) int offsets', 'measured[0]+=stamp()-t0;t0=stamp();\n    if(mode==0 || mode==4){\n     alignas(64) int offsets',1)
fun=fun.replace('if(mode==3){for(int d=0;d<D;++d)for(int v=0;v<D;++v)z.s', 'measured[1]+=stamp()-t0;t0=stamp();\n    if(mode==3){for(int d=0;d<D;++d)for(int v=0;v<D;++v)z.s',1)
fun=fun.replace('mm(D,D,C,z.kend.data(),C,z.delta.data(),D,z.s.data(),D,true,true', 'measured[2]+=stamp()-t0;t0=stamp();mm(D,D,C,z.kend.data(),C,z.delta.data(),D,z.s.data(),D,true,true',1)
fun=fun.replace('if(mode==0 || mode==4)at::native::cpublas::brgemm', 'measured[2]+=stamp()-t0;t0=stamp();\n     if(mode==0 || mode==4)at::native::cpublas::brgemm',1)
fun=fun.replace('    }\n   }\n   if(mode==3)for', '    }\n    measured[3]+=stamp()-t0;\n   }\n   tlayout=stamp();if(mode==3)for',1)
fun=fun.replace('   at::native::cpublas::brgemm_release();', '   measured[4]+=stamp()-tlayout;at::native::cpublas::brgemm_release();',1)
fun=fun.replace('});return states;', '});return {states,times};')
text='#include <chrono>\n'+prefix+'\nnamespace kda_instrumented {\ninline double stamp(){return double(std::chrono::steady_clock::now().time_since_epoch().count());}\n'+fun+'\n}\nTORCH_LIBRARY(kda_profile,m){m.def("forward(Tensor k, Tensor delta, Tensor alpha, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode) -> (Tensor(a!), Tensor)");}\nTORCH_LIBRARY_IMPL(kda_profile,CPU,m){m.impl("forward",kda_instrumented::profile);}\n'
p=Path('/workspace/research/kda_system/kda_profile.cpp');p.write_text(text);os.environ['MAX_JOBS']='2'
from torch.utils.cpp_extension import load
b=Path('/workspace/.cache/torch_extensions/kda_profile');b.mkdir(exist_ok=True);load(name='kda_profile',sources=[str(p)],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
