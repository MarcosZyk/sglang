// Read existing worker allocations; no construction/ensure in the audit.
namespace kda_prefill_ablation {
template<int C,int RV> at::Tensor scratch_bytes() {
 auto out=at::zeros({at::get_num_threads(),5},at::TensorOptions().dtype(at::kLong));
 #pragma omp parallel
 {
  auto* r=out.data_ptr<int64_t>()+5*omp_get_thread_num();
  if(RV==64||omp_get_thread_num()<32){
  auto& w=worker<C,RV>();
  auto fp=[](const auto& v){return int64_t(v.capacity())*4;};
  auto bf=[](const auto& v){return int64_t(v.capacity())*2;};
  r[0]=w.capacity*sizeof(kda_prefill_core::Prepared<C>);
  r[1]=fp(w.prep.q)+fp(w.prep.k)+fp(w.prep.alpha)+fp(w.prep.coeff);
  r[2]=bf(w.row.state_b)+bf(w.row.delta_b)+bf(w.row.delta_t)+fp(w.row.inter)+fp(w.row.delta);
  if(w.reference){auto& z=*w.reference;
   r[3]=fp(z.incoming)+fp(z.weights)+fp(z.state_t)+bf(z.weights_b)+bf(z.state_plain)+bf(z.delta_plain)+2*D*4;
  }
  r[4]=sizeof(w);if(w.reference)r[4]+=sizeof(*w.reference)-2*D*4;
  }
 }
 return out;
}
at::Tensor scratch_audit(int64_t C,bool value){
 if(C==64){TORCH_CHECK(!value,"N full head");return scratch_bytes<64,128>();}
 TORCH_CHECK(C==32,"C32/64");return value?scratch_bytes<32,64>():scratch_bytes<32,128>();
}
}
TORCH_LIBRARY_FRAGMENT(kda_prefill_ablation,m){
 m.def("scratch_audit(int chunk, bool value=False) -> Tensor",kda_prefill_ablation::scratch_audit);
}
