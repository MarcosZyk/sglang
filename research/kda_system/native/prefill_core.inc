// Shared chunk mathematics for production and opt-in single-head ablation.
// Included after normalization, transpose/packing and cache_helpers definitions.
namespace kda_prefill_core {
template<int C> struct alignas(64) Prepared {
  BF rb[2*C*D],coeff[C*C]; float a[C*C]; BF wb[C*D];
  alignas(64) float tail[D];
};
template<int C> struct ReferenceWork {
  alignas(64) float decay[D],weighted[D];
  std::vector<float> incoming,weights,state_t;
  std::vector<BF> weights_b,state_plain,delta_plain;
  ReferenceWork(int RV):incoming(2*C*D),weights(C*D),state_t(D*RV),
    weights_b(C*D),state_plain(D*RV),delta_plain(C*RV) {}
};
inline void convert(BF* dst,const float* src,int64_t count) {
  for(int64_t i=0;i<count;i+=16)
    _mm256_storeu_si256((__m256i*)(dst+i),
      (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(src+i)));
}
inline void pack_plain(BF* __restrict__ dst,const BF* __restrict__ src,int K,int N) {
  // Ordinary, separately compiled BF16 interleave. The installed stock
  // packing ukernel rejects the required full-N=128 layout. Let the compiler
  // vectorize this conventional loop; do not stage extra column-panel copies.
  for(int k=0;k<K;k+=2)for(int n=0;n<N;++n) {
    dst[int64_t(k)*N+2*n]=src[int64_t(k)*N+n];
    dst[int64_t(k)*N+2*n+1]=src[int64_t(k+1)*N+n];
  }
}
// Ordinary SIMD dot; lane FMA and reduction order match kc_coeff_regs.
inline float dot_reference(const float* x,const float* y) {
  __m512 sum=_mm512_setzero_ps();
  for(int d=0;d<D;d+=16)
    sum=_mm512_fmadd_ps(_mm512_loadu_ps(x+d),_mm512_loadu_ps(y+d),sum);
  return _mm512_reduce_add_ps(sum);
}
template<int C> inline void coeff_reference(float* coeff,float* a,
    const float* q,const float* k,const float* alpha,const float* beta,
    int m,int64_t H,int h,ReferenceWork<C>& z) {
  for(int i=0;i<m;++i) {
    std::fill(z.decay,z.decay+D,1.f);
    for(int j=i;j>=0;--j) {
      for(int d=0;d<D;d+=16) {
        auto decay=_mm512_load_ps(z.decay+d);
        if(j<i)decay=_mm512_mul_ps(decay,_mm512_loadu_ps(alpha+(j+1)*D+d));
        _mm512_store_ps(z.decay+d,decay);
        _mm512_store_ps(z.weighted+d,_mm512_mul_ps(decay,_mm512_loadu_ps(k+j*D+d)));
      }
      coeff[i*C+j]=dot_reference(q+i*D,z.weighted);
      if(j<i)a[i*C+j]=beta[int64_t(i)*H+h]*dot_reference(k+i*D,z.weighted);
    }
  }
}
template<int C,bool Reg,bool Producer>
inline void prepare(Prepared<C>& dst,kda_cache_vecnorm_prefill::PrepWork& z,
    ReferenceWork<C>* ref,const BF* qp,const BF* kp,const float* gp,
    const float* bet,int64_t start,int m,int h,int64_t H,int64_t qs,
    int64_t qh,int64_t ks,int64_t kh) {
  for(int i=0;i<m;++i)
    norm_row_vecnorm(z.q.data()+int64_t(i)*D,z.k.data()+int64_t(i)*D,
      z.alpha.data()+int64_t(i)*D,qp+(start+i)*qs+h*qh,
      kp+(start+i)*ks+h*kh,gp+((start+i)*H+h)*D);
  alignas(64) float cumulative[D];std::fill(cumulative,cumulative+D,1.f);
  if constexpr(Producer) {
    kc_incoming_bf16(dst.rb,z.q.data(),z.k.data(),z.alpha.data(),m,cumulative);
  } else {
    for(int i=0;i<m;++i)for(int d=0;d<D;d+=16) {
      auto live=_mm512_mul_ps(_mm512_load_ps(cumulative+d),
                              _mm512_loadu_ps(z.alpha.data()+i*D+d));
      _mm512_store_ps(cumulative+d,live);
      _mm512_storeu_ps(ref->incoming.data()+i*D+d,
        _mm512_mul_ps(_mm512_loadu_ps(z.k.data()+i*D+d),live));
      _mm512_storeu_ps(ref->incoming.data()+(m+i)*D+d,
        _mm512_mul_ps(_mm512_loadu_ps(z.q.data()+i*D+d),live));
    }
    convert(dst.rb,ref->incoming.data(),int64_t(2)*m*D);
  }
  std::fill(z.coeff.begin(),z.coeff.end(),0.f);
  if constexpr(Reg)
    kc_coeff_regs(z.coeff.data(),dst.a,z.q.data(),z.k.data(),z.alpha.data(),
                  bet+start*H,m,C,H,h);
  else
    coeff_reference<C>(z.coeff.data(),dst.a,z.q.data(),z.k.data(),
                      z.alpha.data(),bet+start*H,m,H,h,*ref);
  convert(dst.coeff,z.coeff.data(),C*C);
  std::fill(dst.tail,dst.tail+D,1.f);
  if constexpr(Producer) {
    paired_weight(dst.wb,z.k.data(),z.alpha.data(),m,D,dst.tail);
    const int pairs=((m+1)/2)*2;
    std::fill(dst.wb+int64_t(pairs)*D,dst.wb+int64_t(C)*D,BF(0));
  } else {
    std::fill(ref->weights.begin()+int64_t(m)*D,ref->weights.end(),0.f);
    for(int i=m-1;i>=0;--i)for(int d=0;d<D;d+=16) {
      auto live=_mm512_load_ps(dst.tail+d);
      _mm512_storeu_ps(ref->weights.data()+i*D+d,
        _mm512_mul_ps(_mm512_loadu_ps(z.k.data()+i*D+d),live));
      _mm512_store_ps(dst.tail+d,
        _mm512_mul_ps(live,_mm512_loadu_ps(z.alpha.data()+i*D+d)));
    }
    convert(ref->weights_b.data(),ref->weights.data(),C*D);
    pack_plain(dst.wb,ref->weights_b.data(),C,D);
  }
}
template<int C> inline void solve32(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*32)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*32+16)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*32+16),x1);
    }
    _mm512_storeu_ps(delta+i*32,x0);
    _mm512_storeu_ps(delta+i*32+16,x1);
  }
}
template<int C> inline void solve64(float* delta,const float* a,const float* inter,
                    const BF* v,const float* beta,int m,int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    const auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    __m512 x0=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs),
                                               _mm512_loadu_ps(inter+i*64)));
    __m512 x1=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+16),
                                               _mm512_loadu_ps(inter+i*64+16)));
    __m512 x2=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+32),
                                               _mm512_loadu_ps(inter+i*64+32)));
    __m512 x3=_mm512_mul_ps(b,_mm512_sub_ps(kc_load_bf16(v+int64_t(i)*vs+48),
                                               _mm512_loadu_ps(inter+i*64+48)));
    for(int j=0;j<i;++j) {
      const auto c=_mm512_set1_ps(a[i*C+j]);
      x0=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64),x0);
      x1=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+16),x1);
      x2=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+32),x2);
      x3=_mm512_fnmadd_ps(c,_mm512_loadu_ps(delta+j*64+48),x3);
    }
    _mm512_storeu_ps(delta+i*64,x0);
    _mm512_storeu_ps(delta+i*64+16,x1);
    _mm512_storeu_ps(delta+i*64+32,x2);
    _mm512_storeu_ps(delta+i*64+48,x3);
  }
}


template<int C> inline void solve_reference(float* delta,const float* a,
    const float* inter,const BF* values,const float* beta,int m,int RV,
    int64_t vs,int64_t H,int h) {
  for(int i=0;i<m;++i) {
    auto b=_mm512_set1_ps(beta[int64_t(i)*H+h]);
    for(int v=0;v<RV;v+=16)
      _mm512_storeu_ps(delta+i*RV+v,_mm512_mul_ps(b,
        _mm512_sub_ps(kc_load_bf16(values+int64_t(i)*vs+v),
                     _mm512_loadu_ps(inter+i*RV+v))));
    for(int j=0;j<i;++j) {
      auto c=_mm512_set1_ps(a[i*C+j]);
      for(int v=0;v<RV;v+=16)
        _mm512_storeu_ps(delta+i*RV+v,_mm512_fnmadd_ps(c,
          _mm512_loadu_ps(delta+j*RV+v),_mm512_loadu_ps(delta+i*RV+v)));
    }
  }
}
template<int C> inline void state_reference(BF* dst,const float* state,
                                            int RV,ReferenceWork<C>& z) {
  // Conventional blocked FP32 transpose, then conversion and library B pack.
  for(int v=0;v<RV;v+=16)for(int k=0;k<D;k+=16) {
    __m512 x[16],y[16];
    for(int a=0;a<16;++a)x[a]=_mm512_loadu_ps(state+(v+a)*D+k);
    transpose16(x,y);
    for(int a=0;a<16;++a)_mm512_storeu_ps(z.state_t.data()+(k+a)*RV+v,y[a]);
  }
  convert(z.state_plain.data(),z.state_t.data(),D*RV);
  pack_plain(dst,z.state_plain.data(),D,RV);
}
template<int C> inline void delta_reference(BF* packed,BF* transposed,
    const float* delta,int RV,ReferenceWork<C>& z) {
  convert(z.delta_plain.data(),delta,C*RV);
  pack_plain(packed,z.delta_plain.data(),C,RV);
  // BF16 A operand transpose; every padded element is initialized.
  for(int v=0;v<RV;v+=16)for(int t=0;t<C;t+=16)
    for(int i=t;i<t+16;++i)for(int j=v;j<v+16;++j)
      transposed[j*C+i]=z.delta_plain[i*RV+j];
}
template<int C,bool Reg,bool Producer,bool MergeIncoming=Producer>
inline void consume(const Prepared<C>& p,kda_cache_vecnorm_prefill::RowWork& z,
    ReferenceWork<C>* ref,BF* op,float* state,const BF* vp,const float* bet,
    int64_t start,int m,int h,int v0,int RV,int64_t H,int64_t vs,int64_t vh) {
  if constexpr(Producer)
    kda_cache_vecnorm_prefill::pack_state_rows(z.state_b.data(),state,RV);
  else state_reference<C>(z.state_b.data(),state,RV,*ref);
  // Merging the two incoming products is independent of operand generation/packing.
  if constexpr(MergeIncoming) {
    at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
      p.rb,z.state_b.data(),z.inter.data());
  } else {
    at::native::cpublas::brgemm(m,RV,D,D,RV,RV,false,
      p.rb,z.state_b.data(),z.inter.data());
    at::native::cpublas::brgemm(m,RV,D,D,RV,RV,false,
      p.rb+int64_t(m)*D,z.state_b.data(),z.inter.data()+int64_t(m)*RV);
  }
  const BF* values=vp+start*vs+h*vh+v0;const float* beta=bet+start*H;
  if constexpr(Reg) {
    if(RV==128)kc_solve_128(z.delta.data(),p.a,z.inter.data(),values,beta,m,C,vs,H,h);
    else if(RV==64)solve64<C>(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
    else solve32<C>(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  } else solve_reference<C>(z.delta.data(),p.a,z.inter.data(),values,beta,m,RV,vs,H,h);
  std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);
  if constexpr(Producer)pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);
  else delta_reference<C>(z.delta_b.data(),z.delta_t.data(),z.delta.data(),RV,*ref);
  at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
      p.coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);
  for(int i=0;i<m;++i)for(int d=0;d<RV;d+=16)
    _mm256_storeu_si256((__m256i*)(op+((start+i)*H+h)*D+v0+d),
      (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.inter.data()+int64_t(m+i)*RV+d)));
  if constexpr(Producer)blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);
  for(int r=0;r<RV;++r)for(int d=0;d<D;d+=16)
    _mm512_storeu_ps(state+int64_t(r)*D+d,
      _mm512_mul_ps(_mm512_loadu_ps(state+int64_t(r)*D+d),_mm512_load_ps(p.tail+d)));
  at::native::cpublas::brgemm(RV,D,C,C,D,D,true,z.delta_t.data(),p.wb,state);
}
} // namespace kda_prefill_core
