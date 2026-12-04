
std::vector<at::Tensor> prepare_inputs(
  const at::Tensor& mixed_qkv,const at::Tensor& raw_gate,const at::Tensor& raw_beta,
  const at::Tensor& raw_norm_gate,const at::Tensor& conv_weight,
  const c10::optional<at::Tensor>& conv_bias,const at::Tensor& A_log,
  const at::Tensor& dt_bias,const c10::optional<at::Tensor>& norm_weight,
  const c10::optional<at::Tensor>& norm_bias,const at::Tensor& conv_state,
  const at::Tensor& kda_state,const at::Tensor& cache_indices,
  const at::Tensor& cu,const at::Tensor& prefix_lengths,double lower_bound,
  double norm_eps,bool is_decode,bool make_prefix) {
  TORCH_CHECK(!is_decode,"Prefill only");
  const int64_t T=mixed_qkv.size(0),H=kda_state.size(1);
  reserve_forward_workspace(mixed_qkv,T,H);
  auto idx=cache_indices.to(at::kInt).contiguous();
  auto boundaries=cu.to(at::kInt).contiguous();
  auto packed=packed_conv_weight(conv_weight);
  auto bias=conv_bias.has_value() && conv_bias->defined()?conv_bias->to(at::kFloat).contiguous():at::empty({0},conv_weight.options());
  auto qkv=convolution_stage(mixed_qkv,packed,bias,conv_state,cache_indices,cu,prefix_lengths,false);
  auto operands=gate_stage(raw_gate,raw_beta,A_log,dt_bias,boundaries,T,H,lower_bound,false,make_prefix);
  auto q=qkv.narrow(1,0,H*D).view({T,H,D});
  auto k=qkv.narrow(1,H*D,H*D).view({T,H,D});
  auto v=qkv.narrow(1,2*H*D,H*D).view({T,H,D});
  // Keep the original qkv storage and strides. Norm reuses gate storage.
  return {q,k,v,operands.first.clone(),operands.second.clone(),kda_state.clone(),idx,boundaries};
}
at::Tensor finish(const at::Tensor& core,const at::Tensor& gate,
 const c10::optional<at::Tensor>& weight,const c10::optional<at::Tensor>& bias,double eps) {
 return output_norm_stage(core,gate,weight,bias,core.size(0),core.size(1),eps,false);
}
}
TORCH_LIBRARY(kda_worker_inputs,m) {
 m.def("prepare(Tensor mixed_qkv, Tensor raw_gate, Tensor raw_beta, Tensor raw_norm_gate, Tensor conv_weight, Tensor? conv_bias, Tensor A_log, Tensor dt_bias, Tensor? norm_weight, Tensor? norm_bias, Tensor(a!) conv_state, Tensor kda_state, Tensor cache_indices, Tensor cu, Tensor prefix_lengths, float lower_bound, float norm_eps, bool is_decode, bool make_prefix) -> Tensor[]");
 m.def("finish(Tensor core, Tensor gate, Tensor? weight, Tensor? bias, float eps) -> Tensor");
}
TORCH_LIBRARY_IMPL(kda_worker_inputs,CPU,m) {
 m.impl("prepare",kda_worker_inputs::prepare_inputs);m.impl("finish",kda_worker_inputs::finish);
}
