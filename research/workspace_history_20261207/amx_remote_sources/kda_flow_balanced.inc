// Whole-head cost-aware scheduling candidate.
// Extracted mathematical body from kda_next::run; only task assignment changes.
// Include after the original global BF/D/helpers and focused Scratch definition,
// and after kda_flow_reference::flow_empty_output.
// No compilation/measurement performed by the authoring sub-agent.
// Plan cost: O(J log J + J log P) caller work; O(J+P) metadata.
// Equal-length/B1 cases are mandatory overhead/locality controls.
#include <algorithm>
#include <functional>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>
namespace kda_flow_balanced {
using Result=std::tuple<at::Tensor,at::Tensor>;
Result run(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,const at::Tensor& indices,const at::Tensor& cu,int64_t chunk,int64_t mode,int64_t tune){
 TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu() && g.device().is_cpu() && beta.device().is_cpu() && states.device().is_cpu() && indices.device().is_cpu() && cu.device().is_cpu() && q.scalar_type()==at::kBFloat16 && q.dim()==3 && q.size(2)==D && q.stride(2)==1,"q: CPU BF16 [T,H,128]");
 TORCH_CHECK(k.sizes()==q.sizes() && v.sizes()==q.sizes() && k.scalar_type()==at::kBFloat16 && v.scalar_type()==at::kBFloat16 && k.stride(2)==1 && v.stride(2)==1,"k/v shapes/dtypes");
 TORCH_CHECK(g.sizes()==q.sizes() && g.scalar_type()==at::kFloat && g.is_contiguous(),"g: contiguous float32 [T,H,128]");
 int64_t T=q.size(0),H=q.size(1),N=indices.numel(),pool=states.size(0);
 TORCH_CHECK(beta.dim()==2 && beta.size(0)==T && beta.size(1)==H && beta.scalar_type()==at::kFloat && beta.is_contiguous(),"beta: float32 [T,H]");
 TORCH_CHECK(states.dim()==4 && states.size(1)==H && states.size(2)==D && states.size(3)==D && states.scalar_type()==at::kFloat && states.is_contiguous(),"states: contiguous float32 [pool,H,V,K]");
 TORCH_CHECK(indices.dim()==1 && cu.dim()==1 && indices.scalar_type()==at::kInt && indices.is_contiguous() && cu.scalar_type()==at::kInt && cu.is_contiguous() && cu.numel()==N+1,"index/cu: int32");
 TORCH_CHECK(chunk==16 || chunk==32 || chunk==64 || chunk==128,"chunk16/32/64/128");TORCH_CHECK(mode>=0 && mode<=8,"mode0/1 vector coefficients BF16/FP32;2/3 recurrent;4/5 dense coefficients BF16/FP32");
 auto ip=indices.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();
 TORCH_CHECK(cp[0]==0 && cp[N]==T,"cu covers T");
 for(int n=0;n<N;++n){TORCH_CHECK(ip[n]>=-1 && ip[n]<pool && cp[n]<=cp[n+1],"valid slots/cu");for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j],"slots must be independent");}
 TORCH_CHECK(tune>=0 && tune<=31,"tune0..31: packing plus focused scratch/initialization");
 auto output=kda_flow_reference::flow_empty_output(q,indices,cu);auto final=states;
 auto qp=q.data_ptr<BF>(),kp=k.data_ptr<BF>(),vp=v.data_ptr<BF>(),op=output.data_ptr<BF>();auto gp=g.data_ptr<float>(),bet=beta.data_ptr<float>(),sp=final.data_ptr<float>();
 int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),vs=v.stride(0),vh=v.stride(1);

 // Caller-side LPT plan. Whole heads retain their causal chunk order;
 // only assignment/order across independent heads changes.
 struct WeightedHead { int64_t task, weight; };
 std::vector<WeightedHead> heads;
 heads.reserve(N*H);
 for(int64_t n=0;n<N;++n){
  const int64_t length=int64_t(cp[n+1])-cp[n];
  if(ip[n]<0 || length==0)continue;
  const int64_t weight=(length+chunk-1)/chunk;
  for(int64_t h=0;h<H;++h)heads.push_back({n*H+h,weight});
 }
 if(heads.empty())return {output,final};
 const int64_t P=std::min<int64_t>(std::max(1,at::get_num_threads()),heads.size());
 std::sort(heads.begin(),heads.end(),[](const WeightedHead&a,const WeightedHead&b){
  return a.weight!=b.weight ? a.weight>b.weight : a.task<b.task;
 });
 using LoadBin=std::pair<int64_t,int64_t>;
 std::priority_queue<LoadBin,std::vector<LoadBin>,std::greater<LoadBin>> lightest;
 std::vector<std::vector<int64_t>> bins(P);
 for(int64_t b=0;b<P;++b)lightest.push({0,b});
 for(const auto& head:heads){
  const auto bin=lightest.top();lightest.pop();
  bins[bin.second].push_back(head.task);
  lightest.push({bin.first+head.weight,bin.second});
 }
 std::vector<int64_t> order,offsets(P+1);
 order.reserve(heads.size());
 for(int64_t b=0;b<P;++b){
  offsets[b]=order.size();
  order.insert(order.end(),bins[b].begin(),bins[b].end());
 }
 offsets[P]=order.size();
 at::parallel_for(0,P,0,[&](int64_t lo,int64_t hi){
  ScopedFTZ denormal_scope;
  bool short_only=mode==2,canonical_only=mode==8;
  if(mode==7){
   short_only=true;canonical_only=true;
   for(int64_t b=lo;b<hi;++b)for(int64_t pos=offsets[b];pos<offsets[b+1];++pos){
    const int64_t task=order[pos];const int64_t n=task/H;
    const int64_t length=int64_t(cp[n+1])-cp[n];
    short_only=short_only&&length<=16;
    canonical_only=canonical_only&&length>16;
   }
  }
  Scratch z(chunk,(tune&8)&&short_only,(tune&8)&&canonical_only);
  for(int64_t b=lo;b<hi;++b){
   for(int64_t pos=offsets[b];pos<offsets[b+1];++pos){
    const int64_t task=order[pos];

   int n=task/H,h=task%H;if(ip[n]<0)continue;int selected=(mode==7 ? (cp[n+1]-cp[n]<=16?2:8):mode);float* state=sp+(int64_t(ip[n])*H+h)*D*D;
   if(selected==2){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int value=0;value<D;++value){
      __m512 live[8];__m512 sum=_mm512_setzero_ps();
      for(int b=0;b<8;++b){live[b]=_mm512_mul_ps(_mm512_loadu_ps(state+value*D+b*16),_mm512_loadu_ps(z.e.data()+b*16));sum=_mm512_fmadd_ps(live[b],_mm512_loadu_ps(z.k.data()+b*16),sum);}
      float delta=(float(vp[t*vs+h*vh+value])-_mm512_reduce_add_ps(sum))*bet[t*H+h];sum=_mm512_setzero_ps();
      for(int b=0;b<8;++b){live[b]=_mm512_fmadd_ps(_mm512_loadu_ps(z.k.data()+b*16),_mm512_set1_ps(delta),live[b]);_mm512_storeu_ps(state+value*D+b*16,live[b]);sum=_mm512_fmadd_ps(live[b],_mm512_loadu_ps(z.q.data()+b*16),sum);}
      op[(int64_t(t)*H+h)*D+value]=BF(_mm512_reduce_add_ps(sum));
     }
    }
    continue;
   }
   if(selected!=8)for(int key=0;key<D;++key)for(int value=0;value<D;++value)z.s[key*D+value]=state[value*D+key];
   if(selected==6){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int d=0;d<D;++d)z.delta[d]=float(vp[t*vs+h*vh+d]);
     k3_kda_step(z.s.data(),z.inter.data(),z.q.data(),z.k.data(),z.delta.data(),z.e.data(),bet[t*H+h],D,D);
     for(int d=0;d<D;++d)op[(int64_t(t)*H+h)*D+d]=BF(z.inter[d]);
    }
    for(int v=0;v<D;++v)for(int d=0;d<D;++d)state[v*D+d]=z.s[d*D+v];
    continue;
   }
   if(selected==3){
    for(int t=cp[n];t<cp[n+1];++t){
     norm_row(z.q.data(),z.k.data(),z.e.data(),qp+t*qs+h*qh,kp+t*ks+h*kh,gp+(int64_t(t)*H+h)*D);
     for(int value=0;value<D;value+=16){
      __m512 pred=_mm512_setzero_ps();
      for(int key=0;key<D;++key)pred=_mm512_fmadd_ps(_mm512_loadu_ps(z.s.data()+key*D+value),_mm512_set1_ps(z.k[key]*z.e[key]),pred);
      alignas(64) float val[16];for(int a=0;a<16;++a)val[a]=float(vp[t*vs+h*vh+value+a]);
      __m512 delta=_mm512_mul_ps(_mm512_sub_ps(_mm512_load_ps(val),pred),_mm512_set1_ps(bet[t*H+h])),outv=_mm512_setzero_ps();
      for(int key=0;key<D;++key){auto s=_mm512_fmadd_ps(_mm512_set1_ps(z.k[key]),delta,_mm512_mul_ps(_mm512_loadu_ps(z.s.data()+key*D+value),_mm512_set1_ps(z.e[key])));_mm512_storeu_ps(z.s.data()+key*D+value,s);outv=_mm512_fmadd_ps(s,_mm512_set1_ps(z.q[key]),outv);}
      _mm512_store_ps(val,outv);for(int a=0;a<16;++a)op[(int64_t(t)*H+h)*D+value+a]=BF(val[a]);
     }
    }
   }else{
    bool canonical=selected==8;bool amx=selected==0 || selected==4 || canonical;bool dense=selected==4 || selected==5;int C=chunk;
    for(int start=cp[n];start<cp[n+1];start+=C){
     int m=std::min(C,cp[n+1]-start);
     std::fill(z.coeff.begin(),z.coeff.end(),0.f);
     if((tune&16)&&canonical){std::fill(z.delta.begin()+m*D,z.delta.end(),0.f);}
     else{std::fill(z.delta.begin(),z.delta.end(),0.f);std::fill(z.a.begin(),z.a.end(),0.f);std::fill(z.kend.begin(),z.kend.end(),0.f);}
     for(int i=0;i<m;++i){
      norm_row(z.q.data()+i*D,z.k.data()+i*D,z.e.data()+i*D,qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,gp+(int64_t(start+i)*H+h)*D);
      if(dense)for(int d=0;d<D;++d)z.pfx[i*D+d]=gp[(int64_t(start+i)*H+h)*D+d]+(i?z.pfx[(i-1)*D+d]:0.f);
     }
     // Incoming-state rows use inclusive channelwise decay. No positive exponents.
     alignas(64) float cumulative[D];std::fill(cumulative,cumulative+D,1.f);
     for(int i=0;i<m;++i){
      if(dense)for(int d=0;d<D;d+=16)at::vec::Vectorized<float>::loadu(z.pfx.data()+i*D+d).exp().store(cumulative+d);
      for(int d=0;d<D;++d){if(!dense)cumulative[d]*=z.e[i*D+d];z.r[i*D+d]=z.k[i*D+d]*cumulative[d];z.r[(m+i)*D+d]=z.q[i*D+d]*cumulative[d];}
     }
     if(canonical){
      if(tune&1)blocked_state(z.bp.data(),state);else{
      // Incoming state read: pack canonical S[V,K] directly as VNNI S^T[K,V].
      alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;
      auto offv=_mm512_load_si512(offsets);
      for(int k0=0;k0<D;k0+=2)for(int v0=0;v0<D;v0+=16){
       auto a=(__m256i)_mm512_cvtneps_pbh(_mm512_i32gather_ps(offv,state+v0*D+k0,4));
       auto b=(__m256i)_mm512_cvtneps_pbh(_mm512_i32gather_ps(offv,state+v0*D+k0+1,4));
       auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
       _mm256_storeu_si256((__m256i*)(z.bp.data()+k0*D+2*v0),_mm256_permute2x128_si256(lo,hi,0x20));
       _mm256_storeu_si256((__m256i*)(z.bp.data()+k0*D+2*v0+16),_mm256_permute2x128_si256(lo,hi,0x31));
      }
      }
      for(int i=0;i<2*m;++i)for(int d=0;d<D;d+=16)_mm256_storeu_si256((__m256i*)(z.rb.data()+i*D+d),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.r.data()+i*D+d)));
      at::native::cpublas::brgemm(2*m,D,D,D,D,D,false,z.rb.data(),z.bp.data(),z.inter.data());
     }else mm(2*m,D,D,z.r.data(),D,z.s.data(),D,z.inter.data(),D,false,amx,z.rb.data(),z.bp.data());
     // Bounded safe-gate diagonal blocks: 16 rows, centered per key channel.
     // The K3 bound [-5,0] limits diagonal exponent span to 75 (< FP32/BF16 range).
     // Noncausal entries are discarded after dense products; recurrence remains causal.
     if(dense){
      constexpr int BLOCK=16;alignas(64) float scores[2*BLOCK*BLOCK];
      for(int i0=0;i0<m;i0+=BLOCK){
       int mi=std::min(BLOCK,m-i0),anchor=i0;
       constexpr float fixed_shift=37.5f; // depends only on gate bound and fixed tile size
       for(int i=0;i<mi;++i)for(int d=0;d<D;d+=16){
        auto decay=(at::vec::Vectorized<float>::loadu(z.pfx.data()+(i0+i)*D+d)-(at::vec::Vectorized<float>::loadu(z.pfx.data()+anchor*D+d)-at::vec::Vectorized<float>(fixed_shift))).exp();
        (at::vec::Vectorized<float>::loadu(z.q.data()+(i0+i)*D+d)*decay).store(z.r.data()+i*D+d);
        (at::vec::Vectorized<float>::loadu(z.k.data()+(i0+i)*D+d)*decay).store(z.r.data()+(mi+i)*D+d);
       }
       for(int j0=0;j0<=i0;j0+=BLOCK){
        int nj=std::min(BLOCK,m-j0);
        for(int j=0;j<nj;++j){
         alignas(64) float weighted[D];
         for(int d=0;d<D;d+=16){auto decay=(at::vec::Vectorized<float>::loadu(z.pfx.data()+anchor*D+d)-at::vec::Vectorized<float>(fixed_shift)-at::vec::Vectorized<float>::loadu(z.pfx.data()+(j0+j)*D+d)).exp();(at::vec::Vectorized<float>::loadu(z.k.data()+(j0+j)*D+d)*decay).store(weighted+d);}
         for(int d=0;d<D;++d)z.kend[d*C+j]=weighted[d];
        }
        for(int d=0;d<D;++d)for(int j=nj;j<BLOCK;++j)z.kend[d*C+j]=0.f;
        mm(2*mi,BLOCK,D,z.r.data(),D,z.kend.data(),C,scores,BLOCK,false,amx,z.rb.data(),z.bp.data());
        for(int i=0;i<mi;++i)for(int j=0;j<nj && j0+j<=i0+i;++j){z.coeff[(i0+i)*C+j0+j]=scores[i*BLOCK+j];if(j0+j<i0+i)z.a[(i0+i)*C+j0+j]=bet[(start+i0+i)*H+h]*scores[(mi+i)*BLOCK+j];}
       }
      }
     }else{
     // Stable within-chunk coefficients; channel products replace repeated exp calls.
     for(int i=0;i<m;++i){
      alignas(64) float decay[D];std::fill(decay,decay+D,1.f);
      for(int j=i;j>=0;--j){
       __m512 aq=_mm512_setzero_ps(),ak=_mm512_setzero_ps();
       for(int d=0;d<D;d+=16){auto ev=_mm512_load_ps(decay+d);if(j<i){ev=_mm512_mul_ps(ev,_mm512_loadu_ps(z.e.data()+(j+1)*D+d));_mm512_store_ps(decay+d,ev);}auto weighted=_mm512_mul_ps(ev,_mm512_loadu_ps(z.k.data()+j*D+d));aq=_mm512_fmadd_ps(_mm512_loadu_ps(z.q.data()+i*D+d),weighted,aq);ak=_mm512_fmadd_ps(_mm512_loadu_ps(z.k.data()+i*D+d),weighted,ak);}
       z.coeff[i*C+j]=_mm512_reduce_add_ps(aq);if(j<i)z.a[i*C+j]=bet[(start+i)*H+h]*_mm512_reduce_add_ps(ak);
      }
     }
     }
     // L delta = beta*(v - incoming prediction), unit-lower-triangular L.
     for(int i=0;i<m;++i){
      for(int d=0;d<D;++d)z.delta[i*D+d]=bet[(start+i)*H+h]*(float(vp[(start+i)*vs+h*vh+d])-z.inter[i*D+d]);
      for(int j=0;j<i;++j)for(int d=0;d<D;d+=16){auto delta=_mm512_fnmadd_ps(_mm512_set1_ps(z.a[i*C+j]),_mm512_loadu_ps(z.delta.data()+j*D+d),_mm512_loadu_ps(z.delta.data()+i*D+d));_mm512_storeu_ps(z.delta.data()+i*D+d,delta);}
     }
     mm(m,D,C,z.coeff.data(),C,z.delta.data(),D,z.inter.data()+m*D,D,true,amx,z.ab.data(),z.bp.data());
     for(int i=0;i<m;++i)for(int d=0;d<D;++d)op[(int64_t(start+i)*H+h)*D+d]=BF(z.inter[(m+i)*D+d]);
     if(canonical){
      // Fused reverse decay scan and BF16/VNNI construction, no K_weighted FP32 matrix.
      if(tune&16){std::fill(z.bp.begin()+((m+1)/2)*2*D,z.bp.begin()+C*D,BF(0));if(!(tune&2))std::fill(z.kb.begin(),z.kb.end(),BF(0));}
      else{std::fill(z.bp.begin(),z.bp.end(),BF(0));std::fill(z.kb.begin(),z.kb.end(),BF(0));}
      alignas(64) float tail[D];std::fill(tail,tail+D,1.f);
      if(tune&4)paired_weight(z.bp.data(),z.k.data(),z.e.data(),m,D,tail);else{
      for(int j=m-1;j>=0;--j)for(int d=0;d<D;d+=16){
       auto w=_mm512_mul_ps(_mm512_loadu_ps(z.k.data()+j*D+d),_mm512_load_ps(tail+d));
       _mm512_store_ps(tail+d,_mm512_mul_ps(_mm512_load_ps(tail+d),_mm512_loadu_ps(z.e.data()+j*D+d)));
       if(j%2)_mm512_storeu_ps(z.kend.data()+d,w);
       else{
        auto a=(__m256i)_mm512_cvtneps_pbh(w);auto b=(__m256i)_mm512_cvtneps_pbh(j+1<m?_mm512_loadu_ps(z.kend.data()+d):_mm512_setzero_ps());
        auto lo=_mm256_unpacklo_epi16(a,b),hi=_mm256_unpackhi_epi16(a,b);
        _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d),_mm256_permute2x128_si256(lo,hi,0x20));
        _mm256_storeu_si256((__m256i*)(z.bp.data()+j*D+2*d+16),_mm256_permute2x128_si256(lo,hi,0x31));
       }
      }
      }
      if(tune&2)blocked_delta(z.kb.data(),z.delta.data(),m,D,C,D);else{
      alignas(64) int offsets[16];for(int lane=0;lane<16;++lane)offsets[lane]=lane*D;auto offv=_mm512_load_si512(offsets);
      for(int value=0;value<D;++value)for(int j=0;j<m;j+=16){int count=std::min(16,m-j);__mmask16 mask=(1u<<count)-1;
       auto vals=_mm512_mask_i32gather_ps(_mm512_setzero_ps(),mask,offv,z.delta.data()+j*D+value,4);
       _mm256_storeu_si256((__m256i*)(z.kb.data()+value*C+j),(__m256i)_mm512_cvtneps_pbh(vals));
      }
      }
      for(int value=0;value<D;++value)for(int d=0;d<D;d+=16)_mm512_storeu_ps(state+value*D+d,_mm512_mul_ps(_mm512_loadu_ps(state+value*D+d),_mm512_load_ps(tail+d)));
      at::native::cpublas::brgemm(D,D,C,C,D,D,true,z.kb.data(),z.bp.data(),state);
      continue;
     }
     // Outgoing state: channelwise decay plus one multirow delta update.
     alignas(64) float decay[D];std::fill(decay,decay+D,1.f);
     for(int j=m-1;j>=0;--j){
      if(dense)for(int d=0;d<D;d+=16)(at::vec::Vectorized<float>::loadu(z.pfx.data()+(m-1)*D+d)-at::vec::Vectorized<float>::loadu(z.pfx.data()+j*D+d)).exp().store(decay+d);
      for(int d=0;d<D;++d){if(!dense && j<m-1)decay[d]*=z.e[(j+1)*D+d];z.kend[d*C+j]=z.k[j*D+d]*decay[d];}
     }
     // Dense coefficient scratch occupied columns beyond a short tail.
     for(int d=0;d<D;++d)for(int j=m;j<C;++j)z.kend[d*C+j]=0.f;
     for(int d=0;d<D;++d)for(int value=0;value<D;++value)z.s[d*D+value]*=cumulative[d];
     mm(D,D,C,z.kend.data(),C,z.delta.data(),D,z.s.data(),D,true,amx,z.kb.data(),z.bp.data());
    }
    at::native::cpublas::brgemm_release();
   }
   if(selected!=8)for(int value=0;value<D;++value)for(int key=0;key<D;++key)state[value*D+key]=z.s[key*D+value];
   }
  }
 });
 return {output,final};
}

} // namespace kda_flow_balanced
