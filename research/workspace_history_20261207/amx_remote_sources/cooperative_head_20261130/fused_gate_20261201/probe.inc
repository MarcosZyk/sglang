// Diagnostic only: expose the alpha and beta actually prepared by Phase A.
std::tuple<at::Tensor,at::Tensor> probe(const at::Tensor& q,const at::Tensor& k,
    const at::Tensor& raw_gate,const at::Tensor& raw_beta,
    const at::Tensor& A_log,const at::Tensor& dt_bias,double lower_bound) {
  TORCH_CHECK(q.dim()==3&&q.size(2)==D&&q.scalar_type()==at::kBFloat16&&
              k.sizes()==q.sizes()&&k.scalar_type()==at::kBFloat16,
              "probe q/k BF16 [T,H,128]");
  const int64_t T=q.size(0),H=q.size(1);
  GateInput gate(raw_gate,raw_beta,A_log,dt_bias,T,H,lower_bound);
  auto alpha=at::empty({T,H,D},q.options().dtype(at::kFloat));
  auto beta=at::empty({T,H},q.options().dtype(at::kFloat));
  auto* ap=alpha.data_ptr<float>();auto* bp=beta.data_ptr<float>();
  auto* qp=q.data_ptr<BF>();auto* kp=k.data_ptr<BF>();
  kda_cache_vecnorm_prefill::PrepWork z(C);
  Prepared dst;
  ScopedFTZ ftz;
  for(int64_t start=0;start<T;start+=C) {
    int m=int(std::min<int64_t>(C,T-start));
    for(int h=0;h<H;++h) {
      prepare(dst,z,qp,kp,gate,start,m,h,H,
              q.stride(0),q.stride(1),k.stride(0),k.stride(1));
      for(int i=0;i<m;++i) {
        std::copy(z.alpha.data()+int64_t(i)*D,
                  z.alpha.data()+int64_t(i+1)*D,
                  ap+((start+i)*H+h)*D);
        bp[(start+i)*H+h]=dst.beta[i];
      }
    }
  }
  return {alpha,beta};
}
