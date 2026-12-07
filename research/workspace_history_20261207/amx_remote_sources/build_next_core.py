"""Isolated follow-up: focused core scratch, live-tail initialization, fused raw gates."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/kda_system/experiment_followup_20261106';OUT.mkdir(parents=True,exist_ok=True)
src=ROOT/'research/kda_system/kda_optimality.cpp';original=src.read_text();text=original
old=' Scratch(int C):s(D*D),q(C*D),k(C*D),e(C*D),r(2*C*D),coeff(C*C),a(C*C),inter(2*C*D),delta(C*D),kend(D*C),pfx(C*D),rb(2*C*D),bp(D*D),ab(C*C),db(C*D),kb(D*C){}'
new=' Scratch(int C,bool short_only=false,bool canonical_only=false):s(short_only||canonical_only?0:D*D),q(short_only?D:C*D),k(short_only?D:C*D),e(short_only?D:C*D),r(short_only?0:2*C*D),coeff(short_only?0:C*C),a(short_only?0:C*C),inter(short_only?0:2*C*D),delta(short_only?0:C*D),kend(short_only?0:canonical_only?D:D*C),pfx(short_only||canonical_only?0:C*D),rb(short_only?0:2*C*D),bp(short_only?0:D*D),ab(short_only?0:C*C),db(short_only?0:C*D),kb(short_only?0:D*C){}'
assert text.count(old)==1;text=text.replace(old,new)
text=text.replace('namespace kda_optimality','namespace kda_next').replace('kda_optimality::','kda_next::').replace('TORCH_LIBRARY(kda_optimality,','TORCH_LIBRARY(kda_next,').replace('TORCH_LIBRARY_IMPL(kda_optimality,','TORCH_LIBRARY_IMPL(kda_next,')
text=text.replace('TORCH_CHECK(tune>=0 && tune<=7,"tune0..7")','TORCH_CHECK(tune>=0 && tune<=31,"tune0..31: packing plus focused scratch/initialization")')
old='  ScopedFTZ denormal_scope; Scratch z(chunk);'
new='''  ScopedFTZ denormal_scope;
  bool short_only=mode==2,canonical_only=mode==8;
  if(mode==7){short_only=true;canonical_only=true;for(int64_t task=lo;task<hi;++task){int n=task/H;if(ip[n]<0)continue;int length=cp[n+1]-cp[n];short_only=short_only&&length<=16;canonical_only=canonical_only&&length>16;}}
  Scratch z(chunk,(tune&8)&&short_only,(tune&8)&&canonical_only);'''
assert text.count(old)==1;text=text.replace(old,new)
old='int m=std::min(C,cp[n+1]-start);std::fill(z.delta.begin(),z.delta.end(),0.f);std::fill(z.coeff.begin(),z.coeff.end(),0.f);std::fill(z.a.begin(),z.a.end(),0.f);std::fill(z.kend.begin(),z.kend.end(),0.f);'
new='''int m=std::min(C,cp[n+1]-start);
     std::fill(z.coeff.begin(),z.coeff.end(),0.f);
     if((tune&16)&&canonical){std::fill(z.delta.begin()+m*D,z.delta.end(),0.f);}
     else{std::fill(z.delta.begin(),z.delta.end(),0.f);std::fill(z.a.begin(),z.a.end(),0.f);std::fill(z.kend.begin(),z.kend.end(),0.f);}'''
assert text.count(old)==1;text=text.replace(old,new)
old='std::fill(z.bp.begin(),z.bp.end(),BF(0));std::fill(z.kb.begin(),z.kb.end(),BF(0));'
new='''if(tune&16){std::fill(z.bp.begin()+((m+1)/2)*2*D,z.bp.begin()+C*D,BF(0));if(!(tune&2))std::fill(z.kb.begin(),z.kb.end(),BF(0));}
      else{std::fill(z.bp.begin(),z.bp.end(),BF(0));std::fill(z.kb.begin(),z.kb.end(),BF(0));}'''
assert text.count(old)==1;text=text.replace(old,new)
anchor='TORCH_LIBRARY(kda_next,m){'
assert text.count(anchor)==1
text=text.replace(anchor,(ROOT/'research/kda_system/next_gate_impl.inc').read_text()+'\n'+anchor)
text=text.replace('TORCH_LIBRARY(kda_next,m){','TORCH_LIBRARY(kda_next,m){\n m.def("prepare(Tensor raw_g, Tensor beta, Tensor A_log, Tensor dt_bias, float lower_bound, bool beta_is_raw) -> (Tensor, Tensor)");')
text=text.replace('TORCH_LIBRARY_IMPL(kda_next,CPU,m){','TORCH_LIBRARY_IMPL(kda_next,CPU,m){m.impl("prepare",next_prepare);')
p=ROOT/'research/kda_system/kda_next.cpp';p.write_text(text)
os.environ['MAX_JOBS']='1'
from torch.utils.cpp_extension import load
b=ROOT/'.cache/torch_extensions/kda_next';b.mkdir(parents=True,exist_ok=True)
load(name='kda_next',sources=[str(p)],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),base_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),hashes={str(q.relative_to(ROOT)):hashlib.sha256(q.read_bytes()).hexdigest() for q in [src,p,Path(__file__),ROOT/'research/kda_system/next_gate_impl.inc',b/'kda_next.so']},switches={'8':'Short-call and canonical-core focused workspace','16':'Initialize only live padding; overwrite complete chunks','prepare':'Fused raw-gate bias/softplus/decay and beta preparation'},scope='Isolated follow-up library only; current serving plugin, original sources and original libraries preserved.')
(OUT/'next_build.json').write_text(json.dumps(receipt,indent=2)+'\n');print('ISOLATED NEXT CORE BUILT',flush=True)
