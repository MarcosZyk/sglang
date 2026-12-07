"""Build isolated model-guided kernels; primary source/binary are read-only inputs."""
from pathlib import Path
import hashlib,json,os,time
assert Path('/.dockerenv').exists()
root=Path('/workspace');src=root/'research/kda_system/kda_system.cpp'
s=src.read_text();prefix=s[:s.index('// Independent CPU baseline')]
# Keep the independent baseline definition needed by the copied complete core.
baseline=s[s.index('// Independent CPU baseline'):s.index('using Result=')]
core=s[s.index('using Result='):s.index('// Standalone outgoing-state')]
core=core.replace('int64_t chunk,int64_t mode){','int64_t chunk,int64_t mode,int64_t tune){',1)
core=core.replace('chunk==16 || chunk==32 || chunk==64,"chunk16/32/64"','chunk==16 || chunk==32 || chunk==64 || chunk==128,"chunk16/32/64/128"',1)
anchor=' // Incoming state read: pack canonical S[V,K] directly as VNNI S^T[K,V].'
start=core.index('      // Incoming state read:')
end=core.index('      for(int i=0;i<2*m;',start)
old=core[start:end]
core=core[:start]+'      if(tune&1)blocked_state(z.bp.data(),state);else{\n'+old+'      }\n'+core[end:]
start=core.index('      for(int j=m-1;j>=0;--j)for(int d=0;d<D;d+=16){',core.index('// Fused reverse'))
end=core.index('      alignas(64) int offsets[16];',start)
old=core[start:end]
core=core[:start]+'      if(tune&4)paired_weight(z.bp.data(),z.k.data(),z.e.data(),m,D,tail);else{\n'+old+'      }\n'+core[end:]
start=core.index('      alignas(64) int offsets[16];',core.index('// Fused reverse'))
end=core.index('      for(int value=0;value<D;++value)for(int d=0;',start)
old=core[start:end]
core=core[:start]+'      if(tune&2)blocked_delta(z.kb.data(),z.delta.data(),m,D,C,D);else{\n'+old+'      }\n'+core[end:]
core=core.replace(' auto output=at::zeros', ' TORCH_CHECK(tune>=0 && tune<=7,"tune0..7");\n auto output=at::zeros',1)
update=s[s.index('at::Tensor update('):s.index('TORCH_LIBRARY(kda_system,')]
update=update.replace('at::Tensor update(', 'at::Tensor reference_update(',1)
include=(root/'research/kda_system/kda_optimality_impl.inc').read_text()
text=prefix+baseline+include+'\nnamespace kda_optimality {\n'+core+update+'\n}\n'
text+='''TORCH_LIBRARY(kda_optimality,m){
 m.def("update(Tensor k, Tensor delta, Tensor alpha, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int flags, int rows, int schedule) -> Tensor(a!)");
 m.def("reference_update(Tensor k, Tensor delta, Tensor alpha, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode) -> Tensor(a!)");
 m.def("forward(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode, int tune) -> (Tensor, Tensor(a!))");
}
TORCH_LIBRARY_IMPL(kda_optimality,CPU,m){m.impl("update",tuned_update);m.impl("reference_update",kda_optimality::reference_update);m.impl("forward",kda_optimality::run);}
'''
p=root/'research/kda_system/kda_optimality.cpp';p.write_text(text)
os.environ['MAX_JOBS']='2'
from torch.utils.cpp_extension import load
b=root/'.cache/torch_extensions/kda_optimality';b.mkdir(exist_ok=True)
start=time.monotonic()
load(name='kda_optimality',sources=[str(p)],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
r=root/'reports/kda_system/optimality';r.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
(r/'build.json').write_text(json.dumps({'complete':True,'seconds':time.monotonic()-start,'hashes':{str(p.relative_to(root)):sha(p) for p in [src,root/'.cache/torch_extensions/kda_system/kda_system.so',p,root/'research/kda_system/kda_optimality_impl.inc',Path(__file__),b/'kda_optimality.so']},'flags':{'1':'materialize W only','2':'materialize delta only','4':'16x16 register transpose delta','8':'pair scan without FP32 odd-row staging','16':'outgoing-specific scratch and full-chunk overwrite'},'core_tune':{'1':'blocked incoming state transpose/pack','2':'blocked delta transpose/pack','4':'paired outgoing producer'},'scope':'Isolated new candidate and factorial controls. Primary binary and source unchanged.'},indent=2)+'\n')
print('MODEL-GUIDED EXTENSION BUILT')
