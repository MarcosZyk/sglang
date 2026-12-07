"""Build a weighted-key-only materialization control without changing the measured kernel."""
from pathlib import Path
import hashlib,json,os
assert Path('/.dockerenv').exists()
root=Path('/workspace');source=root/'research/kda_system/kda_system.cpp'
s=source.read_text();prefix=s[:s.index('// Independent CPU baseline')]
fun=s[s.index('at::Tensor update('):s.index('TORCH_LIBRARY(kda_system,')]
def replace(old,new):
    global fun
    assert fun.count(old)==1,(old,fun.count(old))
    fun=fun.replace(old,new)
replace('mode>=0 && mode<=4,"mode0..4"','mode>=0 && mode<=5,"mode0..5"')
replace('}else if(mode==3){for(int d=0;d<D;++d){z.kend[d*C+j]=weighted[d];z.delta[j*D+d]=dp[off+d];}}',
        '}else if(mode==5){for(int d=0;d<D;++d)z.kend[j*D+d]=weighted[d];}\n      else if(mode==3){for(int d=0;d<D;++d){z.kend[d*C+j]=weighted[d];z.delta[j*D+d]=dp[off+d];}}')
replace('    if(mode==0 || mode==4){\n     alignas(64) int offsets',
        '    if(mode==0 || mode==4 || mode==5){\n     alignas(64) int offsets')
replace('     if(mode==0 || mode==4)at::native::cpublas::brgemm',
        '     if(mode==5){pack_b(z.bp.data(),z.kend.data(),C,D,D);at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);}\n     else if(mode==0 || mode==4)at::native::cpublas::brgemm')
text=prefix+'\nnamespace kda_mechanism {\n'+fun+'\n}\nTORCH_LIBRARY(kda_mechanism,m){m.def("update(Tensor k, Tensor delta, Tensor alpha, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode) -> Tensor(a!)");}\nTORCH_LIBRARY_IMPL(kda_mechanism,CPU,m){m.impl("update",kda_mechanism::update);}\n'
p=root/'research/kda_system/kda_mechanism_control.cpp';p.write_text(text)
os.environ['MAX_JOBS']='2'
from torch.utils.cpp_extension import load
b=root/'.cache/torch_extensions/kda_mechanism';b.mkdir(exist_ok=True)
load(name='kda_mechanism',sources=[str(p)],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
r=root/'reports/kda_system/mechanism_model';r.mkdir(exist_ok=True)
(r/'build.json').write_text(json.dumps({'complete':True,'published_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'control_source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'binary_sha256':hashlib.sha256((b/'kda_mechanism.so').read_bytes()).hexdigest(),'scope':'Mode5 changes only weighted-key materialization/packing; canonical FP32 state, delta gather, BRGEMM orientation, chunk, scratch and numerical path are shared with mode0. Modes0/3 are source copies of the published outgoing kernel. No new optimized candidate.'},indent=2)+'\n')
print('WEIGHTED-KEY-ONLY CONTROL BUILT')
