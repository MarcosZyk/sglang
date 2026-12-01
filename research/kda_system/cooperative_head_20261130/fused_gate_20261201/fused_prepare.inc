// Inserted inside the isolated kda_cache_fused_gate namespace.
// Raw gate/beta activation is local to each prepared (head, chunk).
using Vec = at::vec::Vectorized<float>;

inline float scalar_at(const void* data,bool bf16,int64_t offset) {
  return bf16 ? float(reinterpret_cast<const BF*>(data)[offset])
              : reinterpret_cast<const float*>(data)[offset];
}

struct GateInput {
  const void* raw_gate;
  const void* raw_beta;
  bool gate_bf16,beta_bf16;
  int64_t gs,gh,bs,bh;
  std::vector<float> factor,bias;
  float lower_bound;
  bool safe;
  GateInput(const at::Tensor& g,const at::Tensor& beta,
            const at::Tensor& A_log,const at::Tensor& dt_bias,
            int64_t T,int64_t H,double bound)
      : raw_gate(g.data_ptr()),raw_beta(beta.data_ptr()),
        gate_bf16(g.scalar_type()==at::kBFloat16),
        beta_bf16(beta.scalar_type()==at::kBFloat16),
        gs(g.stride(0)),gh(g.dim()==3?g.stride(1):D),
        bs(beta.stride(0)),bh(beta.stride(1)),
        factor(((H+15)/16)*16),bias(H*D),
        lower_bound(float(bound)),safe(!std::isnan(bound)) {
    auto allowed=[](const at::Tensor& x){
      return x.device().is_cpu() &&
        (x.scalar_type()==at::kFloat||x.scalar_type()==at::kBFloat16);
    };
    TORCH_CHECK(allowed(g)&&allowed(beta)&&allowed(A_log)&&allowed(dt_bias),
                "raw gate/beta/A_log/dt_bias must be CPU BF16 or FP32");
    TORCH_CHECK((g.dim()==3&&g.size(0)==T&&g.size(1)==H&&g.size(2)==D&&
                 g.stride(2)==1) ||
                (g.dim()==2&&g.size(0)==T&&g.size(1)==H*D&&g.stride(1)==1),
                "raw gate [T,H,128] or [T,H*128], last dimension contiguous");
    TORCH_CHECK(beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H,
                "raw beta [T,H]");
    TORCH_CHECK(A_log.dim()==1&&A_log.numel()==H,"A_log [H]");
    TORCH_CHECK((dt_bias.dim()==1&&dt_bias.numel()==H*D&&dt_bias.stride(0)==1) ||
                (dt_bias.dim()==2&&dt_bias.size(0)==H&&dt_bias.size(1)==D&&
                 dt_bias.stride(1)==1),
                "dt_bias [H*128] or [H,128]");
    TORCH_CHECK(!safe||(bound>=-5.0&&bound<0.0),
                "safe lower_bound must be in [-5,0)");
    std::vector<float> logs(factor.size(),0.f);
    const void* ap=A_log.data_ptr();
    const bool abf=A_log.scalar_type()==at::kBFloat16;
    for(int64_t h=0;h<H;++h)
      logs[h]=scalar_at(ap,abf,h*A_log.stride(0));
    for(int64_t h=0;h<int64_t(factor.size());h+=16)
      Vec::loadu(logs.data()+h).exp().store(factor.data()+h);
    const void* dp=dt_bias.data_ptr();
    const bool dbf=dt_bias.scalar_type()==at::kBFloat16;
    for(int64_t h=0;h<H;++h)
      for(int64_t d=0;d<D;++d)
        bias[h*D+d]=scalar_at(dp,dbf,dt_bias.dim()==1?
                                h*D+d:h*dt_bias.stride(0)+d);
  }
  const void* gate_row(int64_t token,int h) const {
    const int64_t offset=token*gs+h*gh;
    return gate_bf16
      ? static_cast<const void*>(reinterpret_cast<const BF*>(raw_gate)+offset)
      : static_cast<const void*>(reinterpret_cast<const float*>(raw_gate)+offset);
  }
  float beta_at(int64_t token,int h) const {
    return scalar_at(raw_beta,beta_bf16,token*bs+h*bh);
  }
};

// Same Q/K reduction order as the frozen AVX-512 norm kernel, omitting its
// separate FP32-gate load and exp.
inline void norm_row_qk(float* qn,float* kn,const BF* q,const BF* k) {
  __m512 qsum=_mm512_setzero_ps(),ksum=_mm512_setzero_ps();
  for(int d=0;d<D;d+=16) {
    __m256i qb=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q+d));
    __m256i kb=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k+d));
    __m512 qv=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(qb),16));
    __m512 kv=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(kb),16));
    _mm512_storeu_ps(qn+d,qv);_mm512_storeu_ps(kn+d,kv);
    qsum=_mm512_add_ps(qsum,_mm512_mul_ps(qv,qv));
    ksum=_mm512_add_ps(ksum,_mm512_mul_ps(kv,kv));
  }
  float qs=1e-6f+_mm512_reduce_add_ps(qsum);
  float ks=1e-6f+_mm512_reduce_add_ps(ksum);
  float qscale=1.f/std::sqrt(qs*float(D)),kscale=1.f/std::sqrt(ks);
  __m512 qmul=_mm512_set1_ps(qscale),kmul=_mm512_set1_ps(kscale);
  for(int d=0;d<D;d+=16) {
    _mm512_storeu_ps(qn+d,_mm512_mul_ps(_mm512_loadu_ps(qn+d),qmul));
    _mm512_storeu_ps(kn+d,_mm512_mul_ps(_mm512_loadu_ps(kn+d),kmul));
  }
}

inline void prepare(Prepared& dst,kda_cache_vecnorm_prefill::PrepWork& z,
                    const BF* qp,const BF* kp,const GateInput& gate,
                    int64_t start,int m,int h,int64_t H,int64_t qs,int64_t qh,
                    int64_t ks,int64_t kh) {
  alignas(64) float beta_raw[C]={};
  for(int i=0;i<m;++i)beta_raw[i]=gate.beta_at(start+i,h);
  const Vec one(1.f);
  for(int i=0;i<C;i+=16) {
    Vec v=Vec::loadu(beta_raw+i);
    (one/(one+(-v).exp())).store(dst.beta+i);
  }
  for(int i=0;i<m;++i) {
    float* qrow=z.q.data()+int64_t(i)*D;
    float* krow=z.k.data()+int64_t(i)*D;
    float* arow=z.alpha.data()+int64_t(i)*D;
    norm_row_qk(qrow,krow,
                qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh);
    const void* gp=gate.gate_row(start+i,h);
    const __m512 fac=_mm512_set1_ps(gate.factor[h]);
    const __m512 bound=_mm512_set1_ps(gate.lower_bound);
    for(int d=0;d<D;d+=16) {
      __m512 raw=gate.gate_bf16
        ? kc_load_bf16(reinterpret_cast<const BF*>(gp)+d)
        : _mm512_loadu_ps(reinterpret_cast<const float*>(gp)+d);
      __m512 x=_mm512_add_ps(raw,_mm512_loadu_ps(gate.bias.data()+h*D+d));
      alignas(64) float tmp[16];
      __m512 activated;
      if(!gate.safe) {
        __mmask16 large=_mm512_cmp_ps_mask(x,_mm512_set1_ps(20.f),_CMP_GT_OQ);
        _mm512_store_ps(tmp,_mm512_min_ps(x,_mm512_set1_ps(20.f)));
        Vec::loadu(tmp).exp().log1p().store(tmp);
        __m512 sp=_mm512_mask_blend_ps(large,_mm512_load_ps(tmp),x);
        activated=_mm512_mul_ps(_mm512_sub_ps(_mm512_setzero_ps(),fac),sp);
      } else {
        __m512 u=_mm512_mul_ps(fac,x);
        __m512 neg=_mm512_sub_ps(_mm512_setzero_ps(),
                                 _mm512_max_ps(u,_mm512_set1_ps(-88.f)));
        _mm512_store_ps(tmp,neg);
        Vec::loadu(tmp).exp().store(tmp);
        __m512 sig=_mm512_div_ps(_mm512_set1_ps(1.f),
                                 _mm512_add_ps(_mm512_set1_ps(1.f),_mm512_load_ps(tmp)));
        activated=_mm512_mul_ps(bound,sig);
      }
      _mm512_store_ps(tmp,activated);
      Vec::loadu(tmp).exp().store(arow+d);
    }
  }
  alignas(64) float cumulative[D];
  std::fill(cumulative,cumulative+D,1.f);
  kc_incoming_bf16(dst.rb,z.q.data(),z.k.data(),z.alpha.data(),m,cumulative);
  std::fill(z.coeff.begin(),z.coeff.end(),0.f);
  kc_coeff_regs(z.coeff.data(),dst.a,z.q.data(),z.k.data(),z.alpha.data(),
                dst.beta,m,C,1,0);
  for(int p=0;p<C*C;p+=16)
    _mm256_storeu_si256((__m256i*)(dst.coeff+p),
      (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.coeff.data()+p)));
  std::fill(dst.tail,dst.tail+D,1.f);
  paired_weight(dst.wb,z.k.data(),z.alpha.data(),m,D,dst.tail);
  const int padded_pairs=((m+1)/2)*2;
  std::fill(dst.wb+int64_t(padded_pairs)*D,dst.wb+int64_t(C)*D,BF(0));
}
