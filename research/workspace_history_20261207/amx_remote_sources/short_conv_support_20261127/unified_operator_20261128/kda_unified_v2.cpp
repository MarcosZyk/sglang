// One public CPU operator from projected KDA inputs through gated output norm.
// Internal stages remain explicit for controlled profiling and later fusion.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/boxing/BoxedKernel.h>
#include <torch/library.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace kda_unified {
constexpr int64_t D = 128;
using Clock = std::chrono::steady_clock;
double now_ms() {
  return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}
struct PackedEntry {
  at::Tensor source, packed;
  int64_t version;
};
std::mutex weight_mu;
std::unordered_map<const void*, PackedEntry> weight_cache;

at::Tensor packed_conv_weight(const at::Tensor& weight) {
  TORCH_CHECK(weight.device().is_cpu() && weight.scalar_type()==at::kFloat &&
              weight.dim()==2 && weight.size(1)>=2, "FP32 conv weight [C,W]");
  const void* key=weight.unsafeGetTensorImpl();
  const int64_t version=weight.unsafeGetTensorImpl()->version_counter().current_version();
  std::lock_guard<std::mutex> lock(weight_mu);
  auto it=weight_cache.find(key);
  if(it!=weight_cache.end() && it->second.version==version &&
     it->second.source.is_same(weight)) return it->second.packed;
  auto packed=weight.transpose(0,1).contiguous();
  weight_cache[key]=PackedEntry{weight,packed,version};
  return packed;
}
at::Tensor invoke_tensor(const char* name, std::vector<c10::IValue> args) {
  auto op=c10::Dispatcher::singleton().findSchemaOrThrow(name,"");
  op.callBoxed(&args);
  TORCH_CHECK(args.size()==1 && args[0].isTensor(),name," must return one tensor");
  return args[0].toTensor();
}
bool use_balanced_core(const at::Tensor& idx,const at::Tensor& cu,int64_t H) {
  const auto* slots=idx.data_ptr<int32_t>();
  const auto* offsets=cu.data_ptr<int32_t>();
  int64_t count=0,lo=INT64_MAX,hi=0;
  for(int64_t i=0;i<idx.numel();++i) {
    const int64_t length=int64_t(offsets[i+1])-offsets[i];
    if(slots[i]<0 || length<=0) continue;
    ++count;lo=std::min(lo,length);hi=std::max(hi,length);
  }
  return count>0 && count*H>at::get_num_threads() && hi>=2*lo;
}
std::tuple<at::Tensor,at::Tensor> invoke_core(
    const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& gate,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,bool is_decode,int64_t core_variant) {
  TORCH_CHECK(core_variant==0 || core_variant==1,"core_variant must be 0 or 1");
  std::vector<c10::IValue> args;
  const char* name;
  if(core_variant==0) {
    name="kda_gpu_tuned_pad::core";
    args={q,k,v,gate,beta,state,idx,cu,
      int64_t(64),true,!is_decode,int64_t(64),int64_t(128),int64_t(64),int64_t(16)};
  } else {
    name=(!is_decode && use_balanced_core(idx,cu,q.size(1)))?
      "kda_cache::balanced":"kda_cache::reference";
    args={q,k,v,gate,beta,state,idx,cu,int64_t(32),
      int64_t(is_decode?2:7),int64_t(447)};
  }
  auto op=c10::Dispatcher::singleton().findSchemaOrThrow(name,"");
  op.callBoxed(&args);
  TORCH_CHECK(args.size()==2 && args[0].isTensor() && args[1].isTensor(),
              "KDA core return contract");
  return {args[0].toTensor(),args[1].toTensor()};
}
at::Tensor convolution_stage(const at::Tensor& mixed,const at::Tensor& packed_weight,
   const at::Tensor& bias,const at::Tensor& conv_state,const at::Tensor& idx,
   const at::Tensor& cu,const at::Tensor& prefix,bool is_decode) {
  const int64_t T=mixed.size(0),C=mixed.size(1);
  if(is_decode) {
    const int64_t B=T;
    const int64_t grain=B<=3?B*C+1:(B==4?64:256);
    return invoke_tensor("kda_short_conv::decode",
      {mixed,packed_weight,bias,conv_state,idx,grain});
  }
  auto transposed=mixed.transpose(0,1);
  const int64_t grain=transposed.stride(1)>C && T<=2048?1:
                      std::max<int64_t>(1,T/std::min<int64_t>(at::get_num_threads(),64));
  auto initial=prefix.gt(0);
  auto result=invoke_tensor("kda_short_conv::prefill",
    {transposed,packed_weight,bias,conv_state,initial,idx,cu,grain});
  return result.transpose(0,1);
}
std::pair<at::Tensor,at::Tensor> gate_stage(const at::Tensor& raw_gate,
   const at::Tensor& raw_beta,const at::Tensor& A_log,const at::Tensor& dt_bias,
   int64_t T,int64_t H,double lower_bound,bool owned) {
  auto gate=raw_gate.to(at::kFloat).reshape({T,H,D});
  auto bias=dt_bias.to(at::kFloat).reshape({1,H,D});
  auto factor=A_log.to(at::kFloat).reshape({1,H,1}).exp();
  if(owned) {
    if(raw_gate.scalar_type()==at::kFloat) gate=gate.clone();
    gate.add_(bias);
    if(std::isnan(lower_bound)) {
      gate=at::softplus(gate,1,20);
      gate.mul_(-factor);
    } else {
      TORCH_CHECK(lower_bound>=-5 && lower_bound<0,"safe gate lower bound");
      gate.mul_(factor).sigmoid_().mul_(lower_bound);
    }
  } else {
    gate=gate+bias;
    if(std::isnan(lower_bound)) gate=-factor*at::softplus(gate,1,20);
    else {
      TORCH_CHECK(lower_bound>=-5 && lower_bound<0,"safe gate lower bound");
      gate=lower_bound*at::sigmoid(factor*gate);
    }
  }
  auto beta=raw_beta.to(at::kFloat).reshape({T,H}).sigmoid();
  return {gate.contiguous(),beta.contiguous()};
}
at::Tensor output_norm_stage(const at::Tensor& core_out,const at::Tensor& raw_norm_gate,
  const c10::optional<at::Tensor>& weight,const c10::optional<at::Tensor>& bias,
  int64_t T,int64_t H,double eps) {
  TORCH_CHECK(core_out.scalar_type()==at::kBFloat16 && core_out.sizes()==at::IntArrayRef({T,H,D}),
              "BF16 core output [T,H,128]");
  auto x=core_out.reshape({1,T,H,D});
  auto xf=x.to(at::kFloat);
  auto xf2=x.to(at::kFloat);
  auto sq=xf2*xf2;
  auto mean=sq.mean(-1,true);
  auto inv=(mean+eps).rsqrt();
  auto normalized=xf*inv;
  if(weight.has_value() && weight->defined()) normalized=normalized*weight->to(at::kFloat);
  if(bias.has_value() && bias->defined()) normalized=normalized+bias->to(at::kFloat);
  auto norm_gate=raw_norm_gate.reshape({1,T,H,D}).to(at::kFloat);
  auto result=(normalized*norm_gate.sigmoid()).to(core_out.scalar_type());
  return result.reshape({T,H*D});
}
std::tuple<at::Tensor,c10::optional<at::Tensor>> forward(
  const at::Tensor& mixed_qkv,const at::Tensor& raw_gate,const at::Tensor& raw_beta,
  const at::Tensor& raw_norm_gate,const at::Tensor& conv_weight,
  const c10::optional<at::Tensor>& conv_bias,const at::Tensor& A_log,
  const at::Tensor& dt_bias,const c10::optional<at::Tensor>& norm_weight,
  const c10::optional<at::Tensor>& norm_bias,const at::Tensor& conv_state,
  const at::Tensor& kda_state,const at::Tensor& cache_indices,
  const at::Tensor& cu,const at::Tensor& prefix_lengths,double lower_bound,
  double norm_eps,bool is_decode,int64_t core_variant,bool profiling) {
  const double started=profiling?now_ms():0;
  TORCH_CHECK(mixed_qkv.device().is_cpu() && mixed_qkv.scalar_type()==at::kBFloat16 &&
              mixed_qkv.dim()==2 && mixed_qkv.stride(1)==1,"BF16 projected QKV [T,C]");
  const int64_t T=mixed_qkv.size(0),H=kda_state.size(1);
  TORCH_CHECK(H>0 && mixed_qkv.size(1)==3*H*D,"projected QKV width");
  TORCH_CHECK(kda_state.device().is_cpu() && kda_state.scalar_type()==at::kFloat &&
              kda_state.dim()==4 && kda_state.size(2)==D && kda_state.size(3)==D,
              "FP32 recurrent states [slots,H,128,128]");
  TORCH_CHECK(conv_weight.size(0)==3*H*D && conv_state.size(1)==3*H*D,
              "convolution channels");
  TORCH_CHECK(raw_gate.numel()==T*H*D && raw_beta.numel()==T*H &&
              raw_norm_gate.numel()==T*H*D,"projected gate/beta/norm gate sizes");
  TORCH_CHECK(cache_indices.device().is_cpu() && cu.device().is_cpu() &&
              prefix_lengths.device().is_cpu(),"CPU sequence metadata");
  TORCH_CHECK(cu.numel()==cache_indices.numel()+1 &&
              prefix_lengths.numel()==cache_indices.numel(),"sequence metadata lengths");
  TORCH_CHECK(!is_decode || T==cache_indices.numel(),"decode is one token per request");
  const bool owned=!is_decode && (cache_indices.numel()>1 || prefix_lengths.gt(0).any().item<bool>());
  auto idx=cache_indices.to(at::kInt).contiguous();
  auto boundaries=cu.to(at::kInt).contiguous();
  auto packed=packed_conv_weight(conv_weight);
  auto empty_bias=at::empty({0},conv_weight.options());
  auto bias=(conv_bias.has_value() && conv_bias->defined())?conv_bias->to(at::kFloat).contiguous():empty_bias;
  const double prepared=profiling?now_ms():0;
  auto qkv=convolution_stage(mixed_qkv,packed,bias,conv_state,cache_indices,cu,prefix_lengths,is_decode);
  const double convolved=profiling?now_ms():0;
  auto operands=gate_stage(raw_gate,raw_beta,A_log,dt_bias,T,H,lower_bound,owned);
  const double gated=profiling?now_ms():0;
  auto q=qkv.narrow(1,0,H*D).view({T,H,D});
  auto k=qkv.narrow(1,H*D,H*D).view({T,H,D});
  auto v=qkv.narrow(1,2*H*D,H*D).view({T,H,D});
  auto core=invoke_core(q,k,v,operands.first,operands.second,kda_state,idx,boundaries,is_decode,core_variant);
  TORCH_CHECK(std::get<1>(core).data_ptr()==kda_state.data_ptr(),"state alias");
  const double recurred=profiling?now_ms():0;
  auto output=output_norm_stage(std::get<0>(core),raw_norm_gate,norm_weight,norm_bias,T,H,norm_eps);
  const double finished=profiling?now_ms():0;
  c10::optional<at::Tensor> times;
  if(profiling) times=at::tensor({prepared-started,convolved-prepared,gated-convolved,
                                  recurred-gated,finished-recurred},at::TensorOptions().dtype(at::kDouble));
  return {output,times};
}
}
TORCH_LIBRARY(kda_unified_cpu_v2,m) {
 m.def("forward(Tensor mixed_qkv, Tensor raw_gate, Tensor raw_beta, Tensor raw_norm_gate, Tensor conv_weight, Tensor? conv_bias, Tensor A_log, Tensor dt_bias, Tensor? norm_weight, Tensor? norm_bias, Tensor(a!) conv_state, Tensor(b!) kda_state, Tensor cache_indices, Tensor cu, Tensor prefix_lengths, float lower_bound, float norm_eps, bool is_decode, int core_variant=0, bool profiling=False) -> (Tensor, Tensor?)");
}
TORCH_LIBRARY_IMPL(kda_unified_cpu_v2,CPU,m) {
 m.impl("forward",kda_unified::forward);
}
