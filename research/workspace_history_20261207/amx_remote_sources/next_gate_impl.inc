// Experimental bridge specialization: create activated log-gates once in the CPU layout.
// Float32/BF16 raw inputs, arbitrary token/head strides, contiguous key channels.
// A_log and bias are float32. lower_bound==0 selects the unbounded softplus gate.
template<class Scalar> inline __m512 next_load16(const Scalar* p){
 if constexpr(std::is_same_v<Scalar,float>)return _mm512_loadu_ps(p);
 else return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)),16));
}
template<class G,class B>
std::tuple<at::Tensor,at::Tensor> next_prepare_typed(const at::Tensor& raw,const at::Tensor& beta,const at::Tensor& Alog,const at::Tensor& bias,double bound,bool raw_beta){
 const int64_t T=raw.size(0),H=raw.size(1);auto options=raw.options().dtype(at::kFloat);
 auto gates=at::empty({T,H,D},options),betas=at::empty({T,H},options);
 auto gp=raw.data_ptr<G>();auto bp=beta.data_ptr<B>();auto ap=Alog.data_ptr<float>();auto dp=bias.numel()?bias.data_ptr<float>():nullptr;
 auto out=gates.data_ptr<float>(),bout=betas.data_ptr<float>();std::vector<float> factors(H);for(int64_t h=0;h<H;++h)factors[h]=std::exp(ap[h]);
 at::parallel_for(0,T*H,0,[&](int64_t lo,int64_t hi){
  for(int64_t row=lo;row<hi;++row){int64_t t=row/H,h=row%H;const G* source=gp+t*raw.stride(0)+h*raw.stride(1);auto factor=_mm512_set1_ps(factors[h]);
   for(int d=0;d<D;d+=16){
    auto x=next_load16(source+d);if(dp)x=_mm512_add_ps(x,_mm512_loadu_ps(dp+h*D+d));
    alignas(64) float temporary[16];
    if(bound<0){
     x=_mm512_mul_ps(factor,x);_mm512_store_ps(temporary,_mm512_sub_ps(_mm512_setzero_ps(),x));
     at::vec::Vectorized<float>::loadu(temporary).exp().store(temporary);
     x=_mm512_mul_ps(_mm512_set1_ps(float(bound)),_mm512_div_ps(_mm512_set1_ps(1.f),_mm512_add_ps(_mm512_set1_ps(1.f),_mm512_load_ps(temporary))));
    }else{
     // Stable softplus, including PyTorch's threshold20 branch.
     auto absolute=_mm512_abs_ps(x);_mm512_store_ps(temporary,_mm512_sub_ps(_mm512_setzero_ps(),absolute));
     at::vec::Vectorized<float>::loadu(temporary).exp().log1p().store(temporary);
     auto soft=_mm512_add_ps(_mm512_max_ps(x,_mm512_setzero_ps()),_mm512_load_ps(temporary));
     soft=_mm512_mask_mov_ps(soft,_mm512_cmp_ps_mask(x,_mm512_set1_ps(20.f),_CMP_GT_OQ),x);
     x=_mm512_sub_ps(_mm512_setzero_ps(),_mm512_mul_ps(factor,soft));
    }
    _mm512_storeu_ps(out+row*D+d,x);
   }
   float value=float(bp[t*beta.stride(0)+h*beta.stride(1)]);
   if(raw_beta){float e=std::exp(-std::abs(value));value=value>=0?1.f/(1.f+e):e/(1.f+e);}
   bout[row]=value;
  }
 });return {gates,betas};
}
std::tuple<at::Tensor,at::Tensor> next_prepare(const at::Tensor& raw,const at::Tensor& beta,const at::Tensor& Alog,const at::Tensor& bias,double bound,bool raw_beta){
 TORCH_CHECK(raw.device().is_cpu()&&beta.device().is_cpu()&&Alog.device().is_cpu()&&bias.device().is_cpu(),"CPU gate bridge");
 TORCH_CHECK(raw.dim()==3&&raw.size(2)==D&&raw.stride(2)==1,"raw_g [T,H,128], contiguous channels");
 TORCH_CHECK(raw.scalar_type()==at::kFloat||raw.scalar_type()==at::kBFloat16,"FP32/BF16 raw gate");
 TORCH_CHECK(beta.dim()==2&&beta.size(0)==raw.size(0)&&beta.size(1)==raw.size(1),"beta [T,H]");
 TORCH_CHECK(beta.scalar_type()==at::kFloat||beta.scalar_type()==at::kBFloat16,"FP32/BF16 beta");
 TORCH_CHECK(Alog.scalar_type()==at::kFloat&&Alog.is_contiguous()&&Alog.numel()==raw.size(1),"FP32 A_log per head");
 TORCH_CHECK(bias.scalar_type()==at::kFloat&&bias.is_contiguous()&&(bias.numel()==0||bias.numel()==raw.size(1)*D),"FP32 channel bias or empty tensor");
 TORCH_CHECK(bound==0||(bound>=-5&&bound<0),"Safe bound[-5,0) or0 for unbounded");
 if(raw.scalar_type()==at::kFloat){
  if(beta.scalar_type()==at::kFloat)return next_prepare_typed<float,float>(raw,beta,Alog,bias,bound,raw_beta);
  return next_prepare_typed<float,BF>(raw,beta,Alog,bias,bound,raw_beta);
 }
 if(beta.scalar_type()==at::kFloat)return next_prepare_typed<BF,float>(raw,beta,Alog,bias,bound,raw_beta);
 return next_prepare_typed<BF,BF>(raw,beta,Alog,bias,bound,raw_beta);
}
