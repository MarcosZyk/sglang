// Exploratory direct two-owner split of a single head along value rows.
// Each owner duplicates head-local Q/K preparation, but keeps its own FP32
// state half and advances all chunks without an inter-core barrier.
namespace kda_cache_prefill {
Result split_head(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                  const at::Tensor& g,const at::Tensor& beta,
                  const at::Tensor& states,const at::Tensor& indices,
                  const at::Tensor& cu,int64_t chunk,int64_t value_rows) {
  TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() &&
              v.device().is_cpu() && g.device().is_cpu() &&
              beta.device().is_cpu() && states.device().is_cpu(),
              "CPU tensors required");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16 && q.dim()==3 &&
              q.size(2)==D && q.stride(2)==1 &&
              k.sizes()==q.sizes() && v.sizes()==q.sizes() &&
              k.scalar_type()==at::kBFloat16 && v.scalar_type()==at::kBFloat16 &&
              k.stride(2)==1 && v.stride(2)==1,"q/k/v BF16 [T,H,128]");
  TORCH_CHECK(g.sizes()==q.sizes() && g.scalar_type()==at::kFloat &&
              g.is_contiguous(),"g FP32 [T,H,128]");
  const int64_t T=q.size(0),H=q.size(1),N=indices.numel();
  TORCH_CHECK(beta.scalar_type()==at::kFloat && beta.dim()==2 &&
              beta.size(0)==T && beta.size(1)==H && beta.is_contiguous(),
              "beta FP32 [T,H]");
  TORCH_CHECK(states.scalar_type()==at::kFloat && states.dim()==4 &&
              states.size(1)==H && states.size(2)==D && states.size(3)==D &&
              states.is_contiguous(),"state FP32 [slot,H,128,128]");
  TORCH_CHECK(indices.scalar_type()==at::kInt && indices.is_contiguous() &&
              cu.scalar_type()==at::kInt && cu.is_contiguous() &&
              cu.numel()==N+1,"indices/cu int32");
  TORCH_CHECK(chunk==32 && (value_rows==64 || value_rows==128),
              "exploratory C32, value rows 64 or 128");
  const int C=int(chunk),RV=int(value_rows);
  const int parts=D/RV;
  const auto* ip=indices.data_ptr<int32_t>();
  const auto* cp=cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0]==0 && cp[N]==T,"cu covers packed tokens");
  for(int64_t n=0;n<N;++n)TORCH_CHECK(ip[n]>=0 &&
       ip[n]<states.size(0) && cp[n]<=cp[n+1],"valid live state slot");
  auto output=kda_cache_reference::flow_empty_output(q,indices,cu);
  const auto* qp=q.data_ptr<BF>();const auto* kp=k.data_ptr<BF>();
  const auto* vp=v.data_ptr<BF>();const auto* gp=g.data_ptr<float>();
  const auto* bet=beta.data_ptr<float>();
  auto* sp=states.data_ptr<float>();auto* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1);
  const int64_t vs=v.stride(0),vh=v.stride(1);
  at::parallel_for(0,N*H*parts,0,[&](int64_t lo,int64_t hi){
    ScopedFTZ denormal_scope;
    PrepWork prep(C);
    RowWork rows(C,RV);
    std::vector<BF> rb(int64_t(2)*C*D),coeff(int64_t(C)*C),wb(int64_t(C)*D);
    std::vector<float> a(int64_t(C)*C);
    alignas(64) float cumulative[D],tail[D];
    for(int64_t task=lo;task<hi;++task){
      const int64_t n=task/(H*parts);
      const int h=int((task/parts)%H), value=int(task%parts)*RV;
      float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(value)*D;
      for(int64_t start=cp[n];start<cp[n+1];start+=C){
        const int m=int(std::min<int64_t>(C,cp[n+1]-start));
        for(int i=0;i<m;++i)
          norm_row_vecnorm(prep.q.data()+int64_t(i)*D,
                   prep.k.data()+int64_t(i)*D,
                   prep.alpha.data()+int64_t(i)*D,
                   qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,
                   gp+((start+i)*H+h)*D);
        std::fill(cumulative,cumulative+D,1.f);
        for(int i=0;i<m;++i){
          for(int d=0;d<D;d+=16){
            const auto live=_mm512_mul_ps(_mm512_load_ps(cumulative+d),
                                  _mm512_loadu_ps(prep.alpha.data()+int64_t(i)*D+d));
            _mm512_store_ps(cumulative+d,live);
            const auto kr=_mm512_mul_ps(
                      _mm512_loadu_ps(prep.k.data()+int64_t(i)*D+d),live);
            const auto qr=_mm512_mul_ps(
                      _mm512_loadu_ps(prep.q.data()+int64_t(i)*D+d),live);
            _mm256_storeu_si256((__m256i*)(rb.data()+int64_t(i)*D+d),
                                 (__m256i)_mm512_cvtneps_pbh(kr));
            _mm256_storeu_si256((__m256i*)(rb.data()+int64_t(m+i)*D+d),
                                 (__m256i)_mm512_cvtneps_pbh(qr));
          }
        }
        std::fill(prep.coeff.begin(),prep.coeff.end(),0.f);
        for(int i=0;i<m;++i){
          alignas(64) float decay[D];
          std::fill(decay,decay+D,1.f);
          for(int j=i;j>=0;--j){
            __m512 aq=_mm512_setzero_ps(),ak=_mm512_setzero_ps();
            for(int d=0;d<D;d+=16){
              auto ev=_mm512_load_ps(decay+d);
              if(j<i){
                ev=_mm512_mul_ps(ev,_mm512_loadu_ps(prep.alpha.data()+int64_t(j+1)*D+d));
                _mm512_store_ps(decay+d,ev);
              }
              const auto weighted=_mm512_mul_ps(ev,
                                   _mm512_loadu_ps(prep.k.data()+int64_t(j)*D+d));
              aq=_mm512_fmadd_ps(_mm512_loadu_ps(prep.q.data()+int64_t(i)*D+d),
                                 weighted,aq);
              ak=_mm512_fmadd_ps(_mm512_loadu_ps(prep.k.data()+int64_t(i)*D+d),
                                 weighted,ak);
            }
            prep.coeff[int64_t(i)*C+j]=_mm512_reduce_add_ps(aq);
            if(j<i)a[int64_t(i)*C+j]=bet[(start+i)*H+h]*_mm512_reduce_add_ps(ak);
          }
        }
        for(int64_t p=0;p<int64_t(C)*C;p+=16)
          _mm256_storeu_si256((__m256i*)(coeff.data()+p),
              (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(prep.coeff.data()+p)));
        std::fill(tail,tail+D,1.f);
        paired_weight(wb.data(),prep.k.data(),prep.alpha.data(),m,D,tail);
        const int padded_pairs=((m+1)/2)*2;
        std::fill(wb.data()+int64_t(padded_pairs)*D,wb.data()+int64_t(C)*D,BF(0));
        pack_state_rows(rows.state_b.data(),state,RV);
        at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
                                    rb.data(),rows.state_b.data(),rows.inter.data());
        for(int i=0;i<m;++i){
          for(int d=0;d<RV;++d)
            rows.delta[int64_t(i)*RV+d]=bet[(start+i)*H+h]*
              (float(vp[(start+i)*vs+h*vh+value+d])-rows.inter[int64_t(i)*RV+d]);
          for(int j=0;j<i;++j)
            for(int d=0;d<RV;d+=16){
              const auto delta=_mm512_fnmadd_ps(_mm512_set1_ps(a[int64_t(i)*C+j]),
                _mm512_loadu_ps(rows.delta.data()+int64_t(j)*RV+d),
                _mm512_loadu_ps(rows.delta.data()+int64_t(i)*RV+d));
              _mm512_storeu_ps(rows.delta.data()+int64_t(i)*RV+d,delta);
            }
        }
        std::fill(rows.delta.begin()+int64_t(m)*RV,rows.delta.end(),0.f);
        pack_b(rows.delta_b.data(),rows.delta.data(),C,RV,RV);
        at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
                                    coeff.data(),rows.delta_b.data(),
                                    rows.inter.data()+int64_t(m)*RV);
        for(int i=0;i<m;++i)
          for(int d=0;d<RV;++d)
            op[((start+i)*H+h)*D+value+d]=BF(rows.inter[int64_t(m+i)*RV+d]);
        blocked_delta(rows.delta_t.data(),rows.delta.data(),m,RV,C,RV);
        for(int r=0;r<RV;++r)
          for(int d=0;d<D;d+=16){
            const auto decayed=_mm512_mul_ps(
              _mm512_loadu_ps(state+int64_t(r)*D+d),_mm512_load_ps(tail+d));
            _mm512_storeu_ps(state+int64_t(r)*D+d,decayed);
          }
        at::native::cpublas::brgemm(RV,D,C,C,D,D,true,
                        rows.delta_t.data(),wb.data(),state);
      }
    }
    at::native::cpublas::brgemm_release();
  });
  return {output,states};
}
} // namespace kda_cache_prefill

TORCH_LIBRARY_FRAGMENT(kda_cache,m){
  m.def("split_head(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int value_rows) -> (Tensor, Tensor(a!))");
}
TORCH_LIBRARY_IMPL(kda_cache,CPU,m){
  m.impl("split_head",kda_cache_prefill::split_head);
}
