// Model-guided alternatives; included by the isolated builder, never by the primary binary.
#include <memory>
#include <numeric>

// 16x16 register transpose. Four-row groups first transpose within 128-bit lanes,
// then 128-bit lane shuffles concatenate groups into complete columns.
inline void transpose16(__m512* x, __m512* y) {
 __m512 t[4][4];
 for(int g=0;g<4;++g){
  auto a=_mm512_unpacklo_ps(x[4*g],x[4*g+1]);
  auto b=_mm512_unpackhi_ps(x[4*g],x[4*g+1]);
  auto c=_mm512_unpacklo_ps(x[4*g+2],x[4*g+3]);
  auto d=_mm512_unpackhi_ps(x[4*g+2],x[4*g+3]);
  t[g][0]=_mm512_shuffle_ps(a,c,0x44);t[g][1]=_mm512_shuffle_ps(a,c,0xee);
  t[g][2]=_mm512_shuffle_ps(b,d,0x44);t[g][3]=_mm512_shuffle_ps(b,d,0xee);
 }
 for(int c=0;c<4;++c){
  auto a=_mm512_shuffle_f32x4(t[0][c],t[1][c],0x44);
  auto b=_mm512_shuffle_f32x4(t[2][c],t[3][c],0x44);
  auto d=_mm512_shuffle_f32x4(t[0][c],t[1][c],0xee);
  auto e=_mm512_shuffle_f32x4(t[2][c],t[3][c],0xee);
  y[c]=_mm512_shuffle_f32x4(a,b,0x88);y[c+4]=_mm512_shuffle_f32x4(a,b,0xdd);
  y[c+8]=_mm512_shuffle_f32x4(d,e,0x88);y[c+12]=_mm512_shuffle_f32x4(d,e,0xdd);
 }
}
inline void store_pair(BF* dst,__m512 even,__m512 odd){
 auto a=(__m256i)_mm512_cvtneps_pbh(even),b=(__m256i)_mm512_cvtneps_pbh(odd);
 auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
 _mm256_storeu_si256((__m256i*)dst,_mm256_permute2x128_si256(lo,hi,0x20));
 _mm256_storeu_si256((__m256i*)(dst+16),_mm256_permute2x128_si256(lo,hi,0x31));
}
inline void blocked_delta(BF* dst,const float* src,int m,int rows,int C,int64_t stride){
 for(int j=0;j<C;j+=16)for(int v=0;v<rows;v+=16){
  __m512 x[16],y[16];
  for(int a=0;a<16;++a)x[a]=j+a<m?_mm512_loadu_ps(src+int64_t(j+a)*stride+v):_mm512_setzero_ps();
  transpose16(x,y);
  for(int a=0;a<16;++a)_mm256_storeu_si256((__m256i*)(dst+(v+a)*C+j),(__m256i)_mm512_cvtneps_pbh(y[a]));
 }
}
inline void blocked_state(BF* dst,const float* state){
 for(int v=0;v<D;v+=16)for(int k=0;k<D;k+=16){
  __m512 x[16],y[16];for(int a=0;a<16;++a)x[a]=_mm512_loadu_ps(state+(v+a)*D+k);
  transpose16(x,y);for(int a=0;a<16;a+=2)store_pair(dst+(k+a)*D+2*v,y[a],y[a+1]);
 }
}
inline void paired_weight(BF* dst,const float* k,const float* alpha,int m,int64_t stride,float* tail){
 for(int j=(m-1)&~1;j>=0;j-=2)for(int d=0;d<D;d+=16){
  auto live=_mm512_load_ps(tail+d),odd=_mm512_setzero_ps();
  if(j+1<m){odd=_mm512_mul_ps(_mm512_loadu_ps(k+int64_t(j+1)*stride+d),live);live=_mm512_mul_ps(live,_mm512_loadu_ps(alpha+int64_t(j+1)*stride+d));}
  auto even=_mm512_mul_ps(_mm512_loadu_ps(k+int64_t(j)*stride+d),live);
  live=_mm512_mul_ps(live,_mm512_loadu_ps(alpha+int64_t(j)*stride+d));_mm512_store_ps(tail+d,live);
  store_pair(dst+j*D+2*d,even,odd);
 }
}
struct OutWork {
 std::unique_ptr<Scratch> common;std::vector<BF> a,b;std::vector<float> w,delta,odd;
 BF *aa,*bb;float *ww,*dd,*oo;
 OutWork(int C,int rows,int flags){
  if(flags&16){a.resize(rows*C);b.resize(C*D);if(flags&1)w.resize(C*D);if(flags&2)delta.resize(C*rows);odd.resize(D);aa=a.data();bb=b.data();ww=w.data();dd=delta.data();oo=odd.data();}
  else{common=std::make_unique<Scratch>(C);aa=common->kb.data();bb=common->bp.data();ww=common->kend.data();dd=common->delta.data();oo=common->e.data();}
 }
 void clear(int C,int rows,int flags,int m){
  if(common){std::fill(common->kend.begin(),common->kend.end(),0.f);std::fill(common->delta.begin(),common->delta.end(),0.f);std::fill(common->kb.begin(),common->kb.end(),BF(0));std::fill(common->bp.begin(),common->bp.end(),BF(0));}
  else{if(m<C){std::fill(aa,aa+rows*C,BF(0));std::fill(bb,bb+C*D,BF(0));}if(flags&1)std::fill(ww,ww+C*D,0.f);if(flags&2)std::fill(dd,dd+C*rows,0.f);}
 }
};
at::Tensor tuned_update(const at::Tensor& k,const at::Tensor& delta,const at::Tensor& alpha,const at::Tensor& states,const at::Tensor& idx,const at::Tensor& cu,int64_t chunk,int64_t flags,int64_t rows,int64_t schedule){
 TORCH_CHECK(k.device().is_cpu() && delta.device().is_cpu() && alpha.device().is_cpu() && states.device().is_cpu() && idx.device().is_cpu() && cu.device().is_cpu(),"CPU tensors required");
 TORCH_CHECK(k.scalar_type()==at::kFloat && k.dim()==3 && k.size(2)==D && k.is_contiguous(),"FP32 k[T,H,128]");
 TORCH_CHECK(delta.sizes()==k.sizes() && alpha.sizes()==k.sizes() && delta.scalar_type()==at::kFloat && alpha.scalar_type()==at::kFloat && delta.is_contiguous() && alpha.is_contiguous(),"delta/alpha FP32 contiguous");
 int64_t T=k.size(0),H=k.size(1),N=idx.numel(),C=chunk;
 TORCH_CHECK(states.scalar_type()==at::kFloat && states.dim()==4 && states.size(1)==H && states.size(2)==D && states.size(3)==D && states.is_contiguous(),"state[pool,H,V,K]");
 TORCH_CHECK(idx.dim()==1 && cu.dim()==1 && idx.scalar_type()==at::kInt && cu.scalar_type()==at::kInt && idx.is_contiguous() && cu.is_contiguous() && cu.numel()==N+1,"int32 index/cu");
 TORCH_CHECK(C==16 || C==32 || C==64 || C==128,"C16/32/64/128");TORCH_CHECK(rows==16 || rows==32 || rows==64 || rows==128,"value rows16/32/64/128");TORCH_CHECK(flags>=0 && flags<32 && schedule>=0 && schedule<=2,"flags0..31, schedule0..2");
 TORCH_CHECK(!(flags&8) || !(flags&1),"paired scan and W materialization are mutually exclusive");
 auto ip=idx.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();TORCH_CHECK(cp[0]==0 && cp[N]==T,"cu covers tokens");
 for(int n=0;n<N;++n){TORCH_CHECK(ip[n]>=-1 && ip[n]<states.size(0) && cp[n]>=0 && cp[n]<=cp[n+1],"valid slots/bounds");for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j],"duplicate live slot");}
 auto kp=k.data_ptr<float>(),dp=delta.data_ptr<float>(),ap=alpha.data_ptr<float>(),sp=states.data_ptr<float>();
 const int R=D/rows;int64_t J=N*H*R;int P=at::get_num_threads();std::vector<std::vector<int64_t>> lists;
 if(schedule){lists.resize(P);if(schedule==1){for(int64_t j=0;j<J;++j)lists[j%P].push_back(j);}else{
  std::vector<int64_t> order(J);std::iota(order.begin(),order.end(),0);
  std::stable_sort(order.begin(),order.end(),[&](int64_t a,int64_t b){int na=a/(H*R),nb=b/(H*R);return cp[na+1]-cp[na]>cp[nb+1]-cp[nb];});
  std::vector<int64_t> load(P,0);for(auto j:order){int w=std::min_element(load.begin(),load.end())-load.begin();lists[w].push_back(j);int n=j/(H*R);load[w]+=cp[n+1]-cp[n];}
 }}
 auto execute=[&](int64_t task,OutWork& z){
  int n=task/(H*R),h=(task/R)%H,v0=(task%R)*rows;if(ip[n]<0)return;
  float* state=sp+(int64_t(ip[n])*H+h)*D*D+v0*D;
  for(int start=cp[n];start<cp[n+1];start+=C){int m=std::min<int64_t>(C,cp[n+1]-start);z.clear(C,rows,flags,m);alignas(64) float tail[D];std::fill(tail,tail+D,1.f);
   const float* keys=kp+(int64_t(start)*H+h)*D;const float* gates=ap+(int64_t(start)*H+h)*D;int64_t stride=H*D;
   if(flags&8)paired_weight(z.bb,keys,gates,m,stride,tail);
   else{
    for(int j=m-1;j>=0;--j){alignas(64) float weighted[D];
     for(int d=0;d<D;d+=16){auto live=_mm512_load_ps(tail+d);_mm512_store_ps(weighted+d,_mm512_mul_ps(_mm512_loadu_ps(keys+int64_t(j)*stride+d),live));_mm512_store_ps(tail+d,_mm512_mul_ps(live,_mm512_loadu_ps(gates+int64_t(j)*stride+d)));}
     if(flags&1)std::copy(weighted,weighted+D,z.ww+j*D);
     else if(j%2)std::copy(weighted,weighted+D,z.oo);
     else for(int d=0;d<D;d+=16)store_pair(z.bb+j*D+2*d,_mm512_load_ps(weighted+d),j+1<m?_mm512_loadu_ps(z.oo+d):_mm512_setzero_ps());
    }
    if(flags&1)pack_b(z.bb,z.ww,C,D,D);
   }
   const float* deltas=dp+(int64_t(start)*H+h)*D+v0;int64_t ds=H*D;
   if(flags&2){for(int j=0;j<m;++j)std::copy(deltas+int64_t(j)*ds,deltas+int64_t(j)*ds+rows,z.dd+j*rows);deltas=z.dd;ds=rows;}
   if(flags&4)blocked_delta(z.aa,deltas,m,rows,C,ds);
   else{alignas(64) int offsets[16];for(int a=0;a<16;++a)offsets[a]=a*ds;auto off=_mm512_load_si512(offsets);
    for(int v=0;v<rows;++v)for(int j=0;j<m;j+=16){int count=std::min(16,m-j);__mmask16 mask=(1u<<count)-1;auto vals=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,off,deltas+int64_t(j)*ds+v,4);_mm256_storeu_si256((__m256i*)(z.aa+v*C+j),(__m256i)_mm512_cvtneps_pbh(vals));}
   }
   for(int v=0;v<rows;++v)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+v*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+v*D+d),_mm512_load_ps(tail+d)));
   at::native::cpublas::brgemm(rows,D,C,C,D,D,true,z.aa,z.bb,state);
  }
 };
 at::parallel_for(0,schedule?P:J,0,[&](int64_t lo,int64_t hi){ScopedFTZ scope;OutWork z(C,rows,flags);
  for(int64_t x=lo;x<hi;++x){if(schedule){for(auto j:lists[x])execute(j,z);}else execute(x,z);}
  at::native::cpublas::brgemm_release();
 });return states;
}
