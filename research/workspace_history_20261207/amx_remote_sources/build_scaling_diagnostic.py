"""Build a separate instrumented fork; leave published source/binaries unchanged."""
from pathlib import Path
import hashlib,json,os
assert Path('/.dockerenv').exists()
root=Path('/workspace');source=root/'research/kda_system/kda_system.cpp'
s=source.read_text();prefix=s[:s.index('using Result=')]
fun=s[s.index('at::Tensor update('):s.index('TORCH_LIBRARY(kda_system,')]
def replace(old,new):
 global fun
 assert fun.count(old)==1,(old,fun.count(old))
 fun=fun.replace(old,new)
replace('at::Tensor update(', 'std::tuple<at::Tensor,at::Tensor,at::Tensor> measure(')
replace(' auto kp=k.data_ptr<float>()',
''' auto metrics=at::zeros({N*H,8},states.options().dtype(at::kDouble));
 auto workers=at::zeros({at::get_num_threads(),5},states.options().dtype(at::kDouble));
 auto mp=metrics.data_ptr<double>(),wp=workers.data_ptr<double>();
 auto kp=k.data_ptr<float>()''')
replace('ScopedFTZ scope;Scratch z(C);',
'''const int tid=at::get_thread_num();double* work=wp+tid*5;
 const double callback_begin=stamp();ScopedFTZ scope;
 const double alloc_begin=stamp();Scratch z(C);work[0]+=stamp()-alloc_begin;
 work[2]+=hi-lo;work[3]+=1;work[4]=sched_getcpu();''')
replace('if(ip[n]<0)continue;float* state=',
'''if(ip[n]<0)continue;double* measured=mp+task*8;const double task_begin=stamp();
 double t0=stamp();float* state=''')
replace('   for(int start=cp[n];',
'''   measured[5]+=stamp()-t0;
   for(int start=cp[n];''')
replace('int m=std::min<int64_t>(C,cp[n+1]-start);alignas(64)',
        'int m=std::min<int64_t>(C,cp[n+1]-start);t0=stamp();alignas(64)')
replace('    for(int j=m-1;j>=0;', '    measured[0]+=stamp()-t0;t0=stamp();\n    for(int j=m-1;j>=0;')
replace('    if(mode==0 || mode==4){\n     alignas(64) int offsets',
        '    measured[1]+=stamp()-t0;t0=stamp();\n    if(mode==0 || mode==4){\n     alignas(64) int offsets')
replace('    if(mode==3){for(int d=0;d<D;++d)for(int v=0;v<D;++v)z.s',
        '    measured[2]+=stamp()-t0;t0=stamp();\n    if(mode==3){for(int d=0;d<D;++d)for(int v=0;v<D;++v)z.s')
replace('mm(D,D,C,z.kend.data(),C,z.delta.data(),D,z.s.data(),D,true,true',
        'measured[3]+=stamp()-t0;t0=stamp();mm(D,D,C,z.kend.data(),C,z.delta.data(),D,z.s.data(),D,true,true')
replace('     if(mode==0 || mode==4)at::native::cpublas::brgemm',
        '     measured[3]+=stamp()-t0;t0=stamp();\n     if(mode==0 || mode==4)at::native::cpublas::brgemm')
replace('    }\n   }\n   if(mode==3)for',
        '    }\n    measured[4]+=stamp()-t0;\n   }\n   t0=stamp();if(mode==3)for')
replace('   at::native::cpublas::brgemm_release();',
        '   measured[5]+=stamp()-t0;t0=stamp();at::native::cpublas::brgemm_release();\n   measured[6]+=stamp()-t0;measured[7]=stamp()-task_begin;')
replace('  }\n });return states;',
        '  }\n work[1]+=stamp()-callback_begin;\n });return {states,metrics,workers};')
text='''#include <chrono>
#include <sched.h>
'''+prefix+'''
namespace kda_scale_diag {
inline double stamp(){return std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();}
'''+fun+'''
}
TORCH_LIBRARY(kda_scale_diag,m){m.def("measure(Tensor k, Tensor delta, Tensor alpha, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode) -> (Tensor(a!), Tensor, Tensor)");}
TORCH_LIBRARY_IMPL(kda_scale_diag,CPU,m){m.impl("measure",kda_scale_diag::measure);}
'''
p=root/'research/kda_system/kda_scaling_diagnostic.cpp';p.write_text(text)
os.environ['MAX_JOBS']='2'
from torch.utils.cpp_extension import load
b=root/'.cache/torch_extensions/kda_scale_diag';b.mkdir(exist_ok=True)
load(name='kda_scale_diag',sources=[str(p)],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
r=root/'reports/kda_system/scaling_diagnostic';r.mkdir(exist_ok=True)
(r/'build.json').write_text(json.dumps({'complete':True,'published_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'instrumented_source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 'binary_sha256':hashlib.sha256((b/'kda_scale_diag.so').read_bytes()).hexdigest(),
 'scope':'Separate instrumented fork. Per-task phase elapsed times and actual callback task counts; profile wall times are not plain-kernel speedup evidence.'},indent=2)+'\n')
print('SEPARATE SCALING DIAGNOSTIC BUILT')
