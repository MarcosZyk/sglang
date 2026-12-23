// GPU-dataflow CPU baseline: one public operator with explicit GPU-order stages.
// Internal stages remain explicit for controlled profiling and later fusion.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/boxing/BoxedKernel.h>
#include <torch/library.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace kda_paper_balanced_20261207 {
constexpr int64_t D = 128;
using Clock = std::chrono::steady_clock;
double now_ms() {
  return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count();
}
std::atomic<int64_t> workspace_growth{0};
thread_local std::array<double,5> last_clocks{};
thread_local double last_cpp_clock=0;
thread_local bool trace_prefill=false;
thread_local int trace_count=0;
thread_local std::array<double,20> trace_cpp{};
void trace_begin(){trace_prefill=true;trace_count=0;}
std::vector<double> trace_end(){
  trace_prefill=false;
  TORCH_CHECK(trace_count==20,"Expected 20 prefill cores");
  return {trace_cpp.begin(),trace_cpp.end()};
}
double cpp_clock(){return last_cpp_clock;}
std::tuple<double,double,double,double,double> clocks() {
 return {last_clocks[0],last_clocks[1],last_clocks[2],last_clocks[3],last_clocks[4]};
}
int64_t growth() {return workspace_growth.load(std::memory_order_relaxed);}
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
// A/B switch changes only the KDA graph after the shared projection/conv.
struct CoreResult {
  at::Tensor output,state;
  double cpp_ms=0;
};
bool use_balanced_core(const at::Tensor& idx,const at::Tensor& cu,int64_t H) {
  const auto* slots=idx.data_ptr<int32_t>();
  const auto* offsets=cu.data_ptr<int32_t>();
  int64_t count=0,lo=INT64_MAX,hi=0;
  for(int64_t i=0;i<idx.numel();++i) {
    const int64_t length=int64_t(offsets[i+1])-offsets[i];
    if(slots[i]<0 || length<=0)continue;
    ++count;lo=std::min(lo,length);hi=std::max(hi,length);
  }
  return count>0 && count*H>at::get_num_threads() && hi>=2*lo;
}
CoreResult invoke_core(
    const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& gate_or_prefix,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,bool is_decode,bool safe_gate,
    int64_t variant,const at::Tensor& output) {
  TORCH_CHECK(variant>=0 && variant<=11,"valid three-step variant");
  const char* name;
  std::vector<c10::IValue> args;
  if(!is_decode && variant>=7) {
    TORCH_CHECK(output.defined(),"reserved prefill output");
    if(variant==11) {
      name="kda_llama_stack::run_core_out";
      args={q,k,v,gate_or_prefix,beta,state,idx,cu,output};
    } else if(variant==7) {
      name="kda_paper_gpu_v7::run_out";
      args={q,k,v,gate_or_prefix,beta,state,idx,cu,output,int64_t(64),safe_gate};
    } else {
      name=variant==10?"kda_prefill_ablation::run_value_out":"kda_prefill_ablation::run_out";
      args={q,k,v,gate_or_prefix,beta,state,idx,cu,output,
            int64_t(variant==8?64:32),int64_t(variant==8?1:8),int64_t(variant==8?4:3)};
    }
    auto op=c10::Dispatcher::singleton().findSchemaOrThrow(name,"");
    op.callBoxed(&args);
    TORCH_CHECK(args.size()==3 && args[2].isDouble(),"prefill run_out contract");
    return {args[0].toTensor(),args[1].toTensor(),args[2].toDouble()};
  }
  if(is_decode || (variant>0 && q.size(0)<=16)) {
    name="kda_cache_vecnorm::reference";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(32),
          int64_t(is_decode?2:7),int64_t(447)};
  } else if(variant==0) {
    name="kda_paper_gpu_v7::core_prefill_prefix";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(64),true,safe_gate,false};
  } else if(variant>=5 || variant==1 || variant==2) {
    name="kda_budget_team::forward";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(variant==5?4:1),int64_t(variant==1?1:8),false};
  } else if(variant==4) {
    name="kda_cw64::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(64),
          int64_t(1),int64_t(1),int64_t(0),int64_t(1),int64_t(0),true,int64_t(0)};
  } else {
    name="kda_head_reuse::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(32),
          int64_t(variant==3?2:1),int64_t(variant==1?1:8),int64_t(0),
          int64_t(variant==1?1:2),int64_t(0),true};
  }
  auto op=c10::Dispatcher::singleton().findSchemaOrThrow(name,"");
  op.callBoxed(&args);
  TORCH_CHECK(args.size()==(!is_decode && (variant==0 || ((variant>=5 || variant==1 || variant==2) && q.size(0)>16))?3:2),"KDA core return contract");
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
  auto result=invoke_tensor("kda_short_conv_fused_v2::prefill",
    {transposed,packed_weight,bias,conv_state,initial,idx,cu,grain});
  return result.transpose(0,1);
}
// The caller thread owns these buffers. Gate operands live until the synchronous
// KDA core returns; norm then reuses the same two full-size FP32 buffers.
struct ForwardWorkspace {
  at::Tensor value, temporary, mean, beta, bias, factor, core_output;
  int64_t element_capacity=0, row_capacity=0, head_capacity=0;
};
thread_local ForwardWorkspace forward_workspace;

int64_t reserve_forward_workspace(const at::Tensor& anchor,int64_t tokens,int64_t heads) {
  TORCH_CHECK(anchor.device().is_cpu(),"CPU workspace anchor required");
  TORCH_CHECK(tokens>0 && heads>0 && heads<=INT64_MAX/tokens/D,
              "invalid forward workspace shape");
  const int64_t elements=tokens*heads*D,rows=tokens*heads;
  auto options=at::TensorOptions().device(at::kCPU).dtype(at::kFloat);
  if(elements>forward_workspace.element_capacity) {
    workspace_growth.fetch_add(1,std::memory_order_relaxed);
    auto value=at::empty({elements},options);
    auto temporary=at::empty({elements},options);
    value.zero_();
    temporary.zero_();
    forward_workspace.value=std::move(value);
    forward_workspace.temporary=std::move(temporary);
    forward_workspace.core_output=at::empty({elements},options.dtype(at::kBFloat16));
    forward_workspace.core_output.zero_();
    forward_workspace.element_capacity=elements;
  }
  if(rows>forward_workspace.row_capacity) {
    workspace_growth.fetch_add(1,std::memory_order_relaxed);
    auto mean=at::empty({rows},options);
    auto beta=at::empty({rows},options);
    mean.zero_();
    beta.zero_();
    forward_workspace.mean=std::move(mean);
    forward_workspace.beta=std::move(beta);
    forward_workspace.row_capacity=rows;
  }
  if(heads>forward_workspace.head_capacity) {
    workspace_growth.fetch_add(1,std::memory_order_relaxed);
    auto bias=at::empty({heads*D},options);
    auto factor=at::empty({heads},options);
    bias.zero_();
    factor.zero_();
    forward_workspace.bias=std::move(bias);
    forward_workspace.factor=std::move(factor);
    forward_workspace.head_capacity=heads;
  }
  return (2*forward_workspace.element_capacity+
          2*forward_workspace.row_capacity+
          (D+1)*forward_workspace.head_capacity)*sizeof(float)+
          forward_workspace.element_capacity*sizeof(at::BFloat16);
}

// CPU port of the GPU fused raw-gate/beta/chunk-cumsum stage. The sole
// full-size FP32 gate result is the prefix; RMSNorm later reuses this storage.
std::pair<at::Tensor,at::Tensor> gate_stage(const at::Tensor& raw_gate,
   const at::Tensor& raw_beta,const at::Tensor& A_log,const at::Tensor& dt_bias,
   const at::Tensor& cu,int64_t T,int64_t H,double lower_bound,bool is_decode,
   bool make_prefix) {
  if(is_decode) {
    auto gate=raw_gate.to(at::kFloat).reshape({T,H,D});
    auto bias=dt_bias.to(at::kFloat).reshape({1,H,D});
    auto factor=A_log.to(at::kFloat).reshape({1,H,1}).exp();
    gate=gate+bias;
    if(std::isnan(lower_bound)) gate=-factor*at::softplus(gate,1,20);
    else {
      TORCH_CHECK(lower_bound>=-5 && lower_bound<0,"safe gate lower bound");
      gate=lower_bound*at::sigmoid(factor*gate);
    }
    auto beta=raw_beta.to(at::kFloat).reshape({T,H}).sigmoid();
    return {gate.contiguous(),beta.contiguous()};
  }
  const int64_t elements=T*H*D,rows=T*H;
  TORCH_CHECK(forward_workspace.element_capacity>=elements &&
              forward_workspace.row_capacity>=rows &&
              forward_workspace.head_capacity>=H,
              "reserve_forward_workspace must run before prefill model forward");
  auto prefix=forward_workspace.value.narrow(0,0,elements).view({T,H,D});
  auto beta=forward_workspace.beta.narrow(0,0,rows).view({T,H});
  auto bias=forward_workspace.bias.narrow(0,0,H*D).view({1,H,D});
  auto factor=forward_workspace.factor.narrow(0,0,H).view({1,H,1});
  prefix.copy_(raw_gate.reshape({T,H,D}));
  bias.copy_(dt_bias.reshape({1,H,D}));
  factor.copy_(A_log.reshape({1,H,1}));
  factor.exp_();
  prefix.add_(bias);
  if(std::isnan(lower_bound)) {
    at::softplus_out(prefix,prefix,1,20);
    factor.neg_();
    prefix.mul_(factor);
  } else {
    TORCH_CHECK(lower_bound>=-5 && lower_bound<0,"safe gate lower bound");
    prefix.mul_(factor).sigmoid_().mul_(lower_bound);
  }
  beta.copy_(raw_beta.reshape({T,H}));
  beta.sigmoid_();
  // The AMX graph consumes activated per-token gate; GPU-flow consumes prefix.
  if(!make_prefix)return {prefix,beta};

  // Each (sequence, chunk, head) owns 128 independent FP32 scans.
  struct Chunk {int64_t start,length;};
  static thread_local std::vector<Chunk> chunk_storage;
  auto& chunks=chunk_storage;  // Capture the caller-owned vector by reference.
  chunks.clear();
  auto cp=cu.data_ptr<int>();
  for(int64_t n=0;n<cu.numel()-1;++n)
    for(int64_t t=cp[n];t<cp[n+1];t+=64)
      chunks.push_back({t,std::min<int64_t>(64,cp[n+1]-t)});
  auto gp=prefix.data_ptr<float>();
  at::parallel_for(0,int64_t(chunks.size())*H,0,[&](int64_t lo,int64_t hi){
    for(int64_t job=lo;job<hi;++job) {
      const auto c=chunks[job/H];const int64_t h=job%H;
      float running[D]={};
      for(int64_t i=0;i<c.length;++i) {
        float*row=gp+((c.start+i)*H+h)*D;
        for(int d=0;d<D;++d){running[d]+=row[d];row[d]=running[d];}
      }
    }
  });
  return {prefix,beta};
}

at::Tensor output_norm_stage(const at::Tensor& core_out,const at::Tensor& raw_norm_gate,
  const c10::optional<at::Tensor>& weight,const c10::optional<at::Tensor>& bias,
  int64_t T,int64_t H,double eps,bool is_decode) {
  TORCH_CHECK(core_out.scalar_type()==at::kBFloat16 && core_out.sizes()==at::IntArrayRef({T,H,D}),
              "BF16 core output [T,H,128]");
  auto x=core_out.reshape({1,T,H,D});
  if(is_decode) {
    // Keep the previously validated decode path unchanged.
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
  const int64_t elements=T*H*D,rows=T*H;
  TORCH_CHECK(forward_workspace.element_capacity>=elements &&
              forward_workspace.row_capacity>=rows,
              "reserve_forward_workspace must run before prefill model forward");
  auto value=forward_workspace.value.narrow(0,0,elements).view({1,T,H,D});
  auto temporary=forward_workspace.temporary.narrow(0,0,elements).view({1,T,H,D});
  auto mean=forward_workspace.mean.narrow(0,0,rows).view({1,T,H,1});
  value.copy_(x);                         // BF16 to FP32 once.
  at::mul_out(temporary,value,value);     // Reuse temporary for the square.
  const std::array<int64_t,1> last_dim{{-1}};
  at::mean_out(mean,temporary,at::IntArrayRef(last_dim),true);
  mean.add_(eps).rsqrt_();
  value.mul_(mean);
  if(weight.has_value() && weight->defined()) value.mul_(weight->to(at::kFloat));
  if(bias.has_value() && bias->defined()) value.add_(bias->to(at::kFloat));
  temporary.copy_(raw_norm_gate.reshape({1,T,H,D}));
  temporary.sigmoid_();
  value.mul_(temporary);
  return value.to(core_out.scalar_type()).reshape({T,H*D});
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
  TORCH_CHECK(core_variant>=0 && core_variant<=11,"supported core variant");
  const double started=now_ms();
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
  auto idx=cache_indices.to(at::kInt).contiguous();
  auto boundaries=cu.to(at::kInt).contiguous();
  auto packed=packed_conv_weight(conv_weight);
  static thread_local at::Tensor empty_bias=at::empty({0},at::TensorOptions().device(at::kCPU).dtype(at::kFloat));
  auto bias=(conv_bias.has_value() && conv_bias->defined())?conv_bias->to(at::kFloat).contiguous():empty_bias;
  const double prepared=now_ms();
  auto qkv=convolution_stage(mixed_qkv,packed,bias,conv_state,cache_indices,cu,prefix_lengths,is_decode);
  const double convolved=now_ms();
  auto operands=gate_stage(raw_gate,raw_beta,A_log,dt_bias,boundaries,T,H,
                           lower_bound,is_decode,(core_variant==0||core_variant==7) && !is_decode);
  const double gated=now_ms();
  auto q=qkv.narrow(1,0,H*D).view({T,H,D});
  auto k=qkv.narrow(1,H*D,H*D).view({T,H,D});
  auto v=qkv.narrow(1,2*H*D,H*D).view({T,H,D});
  auto core_output=(!is_decode&&core_variant>=7)?
      forward_workspace.core_output.narrow(0,0,T*H*D).view({T,H,D}):at::Tensor();
  auto core=invoke_core(q,k,v,operands.first,operands.second,kda_state,idx,boundaries,
                        is_decode,!std::isnan(lower_bound),core_variant,core_output);
  last_cpp_clock=core.cpp_ms;
  if(trace_prefill&&!is_decode) {
    TORCH_CHECK(trace_count<20,"prefill trace capacity");
    trace_cpp[trace_count++]=core.cpp_ms;
  }
  TORCH_CHECK(core.state.data_ptr()==kda_state.data_ptr(),"state alias");
  const double recurred=now_ms();
  auto output=output_norm_stage(core.output,raw_norm_gate,norm_weight,norm_bias,T,H,norm_eps,is_decode);
  const double finished=now_ms();
  last_clocks={prepared-started,convolved-prepared,gated-convolved,recurred-gated,finished-recurred};
  c10::optional<at::Tensor> times;
  if(profiling) {
    times=at::tensor({prepared-started,convolved-prepared,gated-convolved,
                      recurred-gated,finished-recurred},
                     at::TensorOptions().dtype(at::kDouble));
  }
  return {output,times};
}
}
TORCH_LIBRARY(kda_paper_balanced_20261207,m) {
 m.def("clocks() -> (float,float,float,float,float)",kda_paper_balanced_20261207::clocks);
 m.def("growth() -> int",kda_paper_balanced_20261207::growth);
 m.def("cpp_clock() -> float",kda_paper_balanced_20261207::cpp_clock);
 m.def("trace_begin() -> ()",kda_paper_balanced_20261207::trace_begin);
 m.def("trace_end() -> float[]",kda_paper_balanced_20261207::trace_end);
 m.def("reserve_forward_workspace(Tensor anchor, int tokens, int heads) -> int");
 m.def("forward(Tensor mixed_qkv, Tensor raw_gate, Tensor raw_beta, Tensor raw_norm_gate, Tensor conv_weight, Tensor? conv_bias, Tensor A_log, Tensor dt_bias, Tensor? norm_weight, Tensor? norm_bias, Tensor(a!) conv_state, Tensor(b!) kda_state, Tensor cache_indices, Tensor cu, Tensor prefix_lengths, float lower_bound, float norm_eps, bool is_decode, int core_variant=0, bool profiling=False) -> (Tensor, Tensor?)");
}
TORCH_LIBRARY_IMPL(kda_paper_balanced_20261207,CPU,m) {
 m.impl("forward",kda_paper_balanced_20261207::forward);
 m.impl("reserve_forward_workspace",kda_paper_balanced_20261207::reserve_forward_workspace);
}
