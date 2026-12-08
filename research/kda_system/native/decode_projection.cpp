// Fixed-shape BF16 gate projection. Shared by Base/Native to keep one P-worker team.
// Weight packing and output storage are owned and reused by the caller.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <omp.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <array>
#include <cstdint>
namespace kda_gate_projection {
using BF=at::BFloat16;
constexpr int K=128,N=4096,T=16,BLOCKS=N/T;
struct alignas(64) TileConfig {
 uint8_t palette=1,start_row=0,reserved[14]{};
 uint16_t cols[16]{};uint8_t rows[16]{};
};
static_assert(sizeof(TileConfig)==64);
void permission(){
 thread_local bool ready=false;
 if(!ready){TORCH_CHECK(syscall(SYS_arch_prctl,0x1023,18)==0,"AMX tile permission");ready=true;}
}
at::Tensor pack(const at::Tensor& w){
 TORCH_CHECK(w.device().is_cpu() && w.scalar_type()==at::kBFloat16 &&
  w.is_contiguous() && w.sizes()==at::IntArrayRef({2,N,K}),"BF16 weight [2,4096,128]");
 auto packed=at::empty({2,BLOCKS,4,16,T,2},w.options());
 const BF* src=w.data_ptr<BF>();BF* dst=packed.data_ptr<BF>();
 // [K-pair,N,K-pair-lane] is the AMX BF16 dot-product weight layout.
 for(int g=0;g<2;++g)for(int b=0;b<BLOCKS;++b)for(int half=0;half<4;++half)
  for(int pair=0;pair<16;++pair)for(int n=0;n<T;++n)for(int lane=0;lane<2;++lane)
   *dst++=src[(g*N+b*T+n)*K+half*32+2*pair+lane];
 return packed;
}
at::Tensor forward(const at::Tensor& x,const at::Tensor& packed,at::Tensor out){
 const int B=x.size(1);
 TORCH_CHECK(x.device().is_cpu() && x.scalar_type()==at::kBFloat16 && x.dim()==3 &&
  x.size(0)==2 && B>=1 && B<=16 && x.size(2)==K && x.stride(2)==1,"BF16 x [2,B,128]");
 TORCH_CHECK(packed.device().is_cpu() && packed.scalar_type()==at::kBFloat16 &&
  packed.is_contiguous() && packed.sizes()==at::IntArrayRef({2,BLOCKS,4,16,T,2}),"packed gate weight");
 TORCH_CHECK(out.device().is_cpu() && out.scalar_type()==at::kBFloat16 &&
  out.is_contiguous() && out.sizes()==at::IntArrayRef({2,B,N}),"caller output [2,B,4096]");
 const BF* xp=x.data_ptr<BF>();const BF* wp=packed.data_ptr<BF>();BF* op=out.data_ptr<BF>();
 const int64_t gate_stride=x.stride(0),row_bytes=x.stride(1)*sizeof(BF);
 #pragma omp parallel
 {
  permission();
  TileConfig cfg;
  cfg.cols[0]=T*sizeof(float);cfg.rows[0]=B;
  cfg.cols[1]=32*sizeof(BF);cfg.rows[1]=B;
  cfg.cols[2]=2*T*sizeof(BF);cfg.rows[2]=16;
  _tile_loadconfig(&cfg);
  alignas(64) float accum[16][T];
  #pragma omp for schedule(static)
  for(int job=0;job<2*BLOCKS;++job){
   const int g=job/BLOCKS,b=job%BLOCKS;
   _tile_zero(0);
   for(int half=0;half<4;++half){
    _tile_loadd(1,xp+g*gate_stride+half*32,row_bytes);
    _tile_loadd(2,wp+job*K*T+half*32*T,2*T*sizeof(BF));
    _tile_dpbf16ps(0,1,2);
   }
   _tile_stored(0,accum,T*sizeof(float));
   for(int r=0;r<B;++r)
    _mm256_storeu_si256((__m256i*)(op+(g*B+r)*N+b*T),
     (__m256i)_mm512_cvtneps_pbh(_mm512_load_ps(accum[r])));
  }
  _tile_release();
 }
 return out;
}
}
TORCH_LIBRARY(kda_gate_projection,m){
 m.def("pack(Tensor weight) -> Tensor");m.def("forward(Tensor x, Tensor packed, Tensor(a!) out) -> Tensor(a!)");
}
TORCH_LIBRARY_IMPL(kda_gate_projection,CPU,m){
 m.impl("pack",kda_gate_projection::pack);m.impl("forward",kda_gate_projection::forward);
}
