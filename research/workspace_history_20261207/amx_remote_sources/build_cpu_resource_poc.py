"""Isolated CPU resource PoC: gate grain and cache-blocked short recurrence."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/kda_system/cpu_resources_20261109';OUT.mkdir(parents=True,exist_ok=True)
original=(ROOT/'research/kda_system/kda_optimality.cpp').read_text()
start=original.index('inline void norm_row(');brace=original.index('{',start);depth=1;end=brace+1
while depth:
    depth+=(original[end]=='{')-(original[end]=='}');end+=1
norm=original[start:end]
gate=(ROOT/'research/kda_system/next_gate_impl.inc').read_text()
assert gate.count('at::parallel_for(0,T*H,0,')==1
gate=gate.replace('at::parallel_for(0,T*H,0,','at::parallel_for(0,T*H,256,')
head='''#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <immintrin.h>
#include <cmath>
#include <type_traits>
#include <vector>
namespace kda_cpu_resources {
constexpr int D=128;
using BF=at::BFloat16;
struct ScopedFTZ { unsigned old; ScopedFTZ():old(_mm_getcsr()){_mm_setcsr(old|0x8040);} ~ScopedFTZ(){_mm_setcsr(old);} };
'''
short=r'''
std::tuple<at::Tensor,at::Tensor> short_forward(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,const at::Tensor& pool,const at::Tensor& idx,const at::Tensor& cu,int64_t rows){
 TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&g.device().is_cpu()&&beta.device().is_cpu()&&pool.device().is_cpu()&&idx.device().is_cpu()&&cu.device().is_cpu(),"CPU only");
 TORCH_CHECK(q.dim()==3&&q.size(2)==D&&q.scalar_type()==at::kBFloat16&&q.stride(2)==1,"Q BF16[T,H,128] contiguous channels");
 TORCH_CHECK(k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&k.scalar_type()==at::kBFloat16&&v.scalar_type()==at::kBFloat16&&k.stride(2)==1&&v.stride(2)==1,"matching strided BF16 K/V");
 int64_t T=q.size(0),H=q.size(1),N=idx.numel();
 TORCH_CHECK(g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous(),"FP32 contiguous activated log gates");
 TORCH_CHECK(beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H&&beta.scalar_type()==at::kFloat&&beta.is_contiguous(),"FP32 beta[T,H]");
 TORCH_CHECK(pool.dim()==4&&pool.size(1)==H&&pool.size(2)==D&&pool.size(3)==D&&pool.scalar_type()==at::kFloat&&pool.is_contiguous(),"FP32 state[pool,H,V,K]");
 TORCH_CHECK(idx.dim()==1&&idx.scalar_type()==at::kInt&&idx.is_contiguous()&&cu.dim()==1&&cu.numel()==N+1&&cu.scalar_type()==at::kInt&&cu.is_contiguous(),"indices/boundaries int32");
 TORCH_CHECK(rows==16||rows==32||rows==64||rows==128,"value rows16/32/64/128");
 auto ip=idx.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();TORCH_CHECK(cp[0]==0&&cp[N]==T,"boundaries cover T");
 for(int n=0;n<N;++n){TORCH_CHECK(cp[n]<=cp[n+1]&&cp[n+1]-cp[n]<=16&&ip[n]>=-1&&ip[n]<pool.size(0),"short append/valid state slot");for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"distinct live slots");}
 auto out=at::zeros(q.sizes(),q.options());auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>(),op=out.data_ptr<BF>();auto gp=g.data_ptr<float>(),bp=beta.data_ptr<float>(),sp=pool.data_ptr<float>();
 at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){ScopedFTZ scope;alignas(64) float qn[D],kn[D],eg[D];
  for(int64_t task=lo;task<hi;++task){int n=task/H,h=task%H;if(ip[n]<0)continue;float* state=sp+(int64_t(ip[n])*H+h)*D*D;
   // Value rows are independent. Keep one state block live across all tokens;
   // repeat the shared O(D) normalization in exchange for state locality.
   for(int v0=0;v0<D;v0+=rows)for(int t=cp[n];t<cp[n+1];++t){
    norm_row(qn,kn,eg,qp+t*q.stride(0)+h*q.stride(1),kp+t*k.stride(0)+h*k.stride(1),gp+(int64_t(t)*H+h)*D);
    for(int value=v0;value<v0+rows;++value){
     __m512 live[8];__m512 sum=_mm512_setzero_ps();
     for(int b=0;b<8;++b){live[b]=_mm512_mul_ps(_mm512_loadu_ps(state+value*D+b*16),_mm512_load_ps(eg+b*16));sum=_mm512_fmadd_ps(live[b],_mm512_load_ps(kn+b*16),sum);}
     float delta=(float(vp[t*v.stride(0)+h*v.stride(1)+value])-_mm512_reduce_add_ps(sum))*bp[t*H+h];sum=_mm512_setzero_ps();
     for(int b=0;b<8;++b){live[b]=_mm512_fmadd_ps(_mm512_load_ps(kn+b*16),_mm512_set1_ps(delta),live[b]);_mm512_storeu_ps(state+value*D+b*16,live[b]);sum=_mm512_fmadd_ps(live[b],_mm512_load_ps(qn+b*16),sum);}
     op[(int64_t(t)*H+h)*D+value]=BF(_mm512_reduce_add_ps(sum));
    }
   }
  }
 });return {out,pool};
}
TORCH_LIBRARY(kda_cpu_resources,m){
 m.def("prepare(Tensor raw_g, Tensor beta, Tensor A_log, Tensor dt_bias, float lower_bound, bool beta_is_raw) -> (Tensor, Tensor)");
 m.def("short(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) pool, Tensor idx, Tensor cu, int rows) -> (Tensor, Tensor(a!))");
}
TORCH_LIBRARY_IMPL(kda_cpu_resources,CPU,m){m.impl("prepare",next_prepare);m.impl("short",short_forward);}
}
'''
source=ROOT/'research/kda_system/kda_cpu_resources.cpp';source.write_text(head+norm+'\n'+gate+'\n'+short)
os.environ['MAX_JOBS']='1'
from torch.utils.cpp_extension import load
build=ROOT/'.cache/torch_extensions/kda_cpu_resources';build.mkdir(parents=True,exist_ok=True)
load(name='kda_cpu_resources',sources=[str(source)],build_directory=str(build),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),source,build/'kda_cpu_resources.so']},gate_grain_rows=256,short_value_rows=[16,32,64,128],scope='Isolated resource-control PoC; existing serving kernels, sources and numerical formulas are preserved. Short recurrence changes only value-row/token loop order; raw-gate policy changes parallel grain.')
(OUT/'build.json').write_text(json.dumps(receipt,indent=2)+'\n');print('CPU RESOURCE POC BUILT',flush=True)
