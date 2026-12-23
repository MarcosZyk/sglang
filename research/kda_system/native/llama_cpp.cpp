// Benchmark adapter for the unmodified upstream GGML CPU graph.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <cmath>
#include <torch/library.h>
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <chrono>
#include <memory>
#include <map>
#include <array>
#ifndef KDA_LLAMA_NAMESPACE
#define KDA_LLAMA_NAMESPACE kda_llama_cpp
#endif
#include <vector>
#include <omp.h>
#include <sched.h>

namespace KDA_LLAMA_NAMESPACE {
struct Plan {
  ggml_context * ctx = nullptr;
  ggml_backend_buffer_t buffer = nullptr;
  ggml_threadpool * pool = nullptr;
  ggml_cgraph * graph = nullptr;
  ggml_cplan compute{};
  ggml_tensor * inputs[6]{};
  ggml_tensor * result = nullptr;
  std::vector<uint8_t> work;
  std::vector<ggml_backend_buffer_t> external;
  int64_t T, H;
  int threads;
  Plan(const at::Tensor & q, const at::Tensor & k, const at::Tensor & v,
       const at::Tensor & g, const at::Tensor & beta, const at::Tensor & state,
       const at::Tensor & output, int count) : T(q.size(0)), H(q.size(1)), threads(count) {
    ggml_cpu_init();
    ctx = ggml_init({ggml_tensor_overhead()*48 + ggml_graph_overhead_custom(64, false), nullptr, true});
    TORCH_CHECK(ctx, "GGML context");
    graph = ggml_new_graph_custom(ctx, 64, false);
    const at::Tensor raw[] = {q,k,v};
    for (int i=0;i<3;++i) {
      inputs[i] = ggml_new_tensor_4d(ctx, GGML_TYPE_BF16, 128, H, T, 1);
      inputs[i]->nb[1] = raw[i].stride(1)*2;
      inputs[i]->nb[2] = raw[i].stride(0)*2;
      inputs[i]->nb[3] = T*inputs[i]->nb[2];
      inputs[i]->data = raw[i].data_ptr();
    }
    inputs[3] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128,H,T,1);
    inputs[4] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,H,T,1);
    inputs[5] = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128,128,H,1);
    inputs[3]->data = g.data_ptr(); inputs[4]->data = beta.data_ptr();
    inputs[5]->data = state.data_ptr();
    auto norm = [&](ggml_tensor * x) {
      x = ggml_cast(ctx,x,GGML_TYPE_F32);
      return ggml_scale(ctx,ggml_rms_norm(ctx,x,1e-6f/128),1.0f/sqrtf(128.0f));
    };
    auto scan = ggml_gated_delta_net_ext(ctx,norm(inputs[0]),norm(inputs[1]),
      ggml_cast(ctx,inputs[2],GGML_TYPE_F32),inputs[3],inputs[4],inputs[5],
      nullptr,nullptr,nullptr,nullptr,false);
    auto attn = ggml_view_4d(ctx,scan,128,H,T,1,128*4,128*H*4,128*H*T*4,0);
    result = ggml_cast(ctx,attn,GGML_TYPE_BF16);
    result->data = output.data_ptr();
    auto final_state = ggml_view_4d(ctx,scan,128,128,H,1,128*4,128*128*4,
      128*128*H*4,128*H*T*4);
    ggml_build_forward_expand(graph,result);
    ggml_build_forward_expand(graph,ggml_cpy(ctx,final_state,inputs[5]));
    for(auto tensor : {inputs[0],inputs[1],inputs[2],inputs[3],inputs[4],inputs[5],result}) {
      void * address=tensor->data;
      tensor->data=nullptr;
      auto ext=ggml_backend_cpu_buffer_from_ptr(address,ggml_nbytes(tensor));
      external.push_back(ext);
      TORCH_CHECK(ggml_backend_tensor_alloc(ext,tensor,address)==GGML_STATUS_SUCCESS,"GGML external tensor");
    }
    buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_cpu_buffer_type());
    TORCH_CHECK(buffer,"GGML tensor allocation");
    auto params = ggml_threadpool_params_default(threads);
    pool = ggml_threadpool_new(&params);
    TORCH_CHECK(pool,"GGML pool");
    compute = ggml_graph_plan(graph,threads,pool);
    work.resize(compute.work_size);
    compute.work_data = work.data();
  }
  ~Plan() {
    if(pool)ggml_threadpool_free(pool);
    if(buffer)ggml_backend_buffer_free(buffer);
    if(ctx)ggml_free(ctx);
    for(auto ext : external)ggml_backend_buffer_free(ext);
  }
};
// One GGML workspace per shape, shared across all model layers on this caller.
using Key = std::array<int64_t,9>;
thread_local std::map<Key,std::unique_ptr<Plan>> plans;
thread_local int64_t reservations=0;
Key key(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,int64_t threads) {
  return {q.size(0),q.size(1),threads,q.stride(0),q.stride(1),
          k.stride(0),k.stride(1),v.stride(0),v.stride(1)};
}
void check(const at::Tensor & q,const at::Tensor & k,const at::Tensor & v,
    const at::Tensor & g,const at::Tensor & beta,const at::Tensor & state,
    const at::Tensor & output,int64_t threads) {
  for(const auto & x : {q,k,v,g,beta,state,output})TORCH_CHECK(x.device().is_cpu(),"CPU");
  TORCH_CHECK(q.dim()==3&&q.size(2)==128&&q.scalar_type()==at::kBFloat16,"BF16 Q");
  TORCH_CHECK(k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&
    k.scalar_type()==q.scalar_type()&&v.scalar_type()==q.scalar_type(),"QKV shape/type");
  TORCH_CHECK(q.stride(2)==1&&k.stride(2)==1&&v.stride(2)==1,"contiguous rows");
  TORCH_CHECK(g.scalar_type()==at::kFloat&&g.sizes()==q.sizes()&&g.is_contiguous(),"gate");
  TORCH_CHECK(beta.scalar_type()==at::kFloat&&beta.sizes()==at::IntArrayRef({q.size(0),q.size(1)})
    &&beta.is_contiguous(),"beta");
  TORCH_CHECK(state.scalar_type()==at::kFloat&&state.sizes()==
    at::IntArrayRef({1,q.size(1),128,128})&&state.is_contiguous(),"B1 state");
  TORCH_CHECK(output.scalar_type()==at::kBFloat16&&output.sizes()==q.sizes()
    &&output.is_contiguous(),"output");
  TORCH_CHECK(threads==at::get_num_threads()&&threads>0,"worker budget");
}
void reserve(const at::Tensor & q,const at::Tensor & k,const at::Tensor & v,
    const at::Tensor & g,const at::Tensor & beta,const at::Tensor & state,
    const at::Tensor & output,int64_t threads) {
  check(q,k,v,g,beta,state,output,threads);
  auto id=key(q,k,v,threads);
  if(plans.find(id)==plans.end()) {
    plans.emplace(id,std::make_unique<Plan>(q,k,v,g,beta,state,output,int(threads)));
    ++reservations;
  }
}
double run_out(const at::Tensor & q,const at::Tensor & k,const at::Tensor & v,
    const at::Tensor & g,const at::Tensor & beta,const at::Tensor & state,
    const at::Tensor & output,int64_t threads) {
  const auto start=std::chrono::steady_clock::now();
  check(q,k,v,g,beta,state,output,threads);
  auto it=plans.find(key(q,k,v,threads));
  TORCH_CHECK(it!=plans.end(),"reserve first");
  auto& plan=it->second;
  const at::Tensor raw[]={q,k,v,g,beta,state};
  for(int i=0;i<6;++i)plan->inputs[i]->data=raw[i].data_ptr();
  plan->result->data=output.data_ptr();
  // CPY is a view of its destination. Rebind every view, including the final
  // state CPY target, whenever serving selects another layer/slot/allocation.
  // CPU graph_compute uses tensor data directly; external buffers are non-owning
  // allocation metadata only (no backend transfer or scheduler API here).
  for(auto t=ggml_get_first_tensor(plan->ctx);t;t=ggml_get_next_tensor(plan->ctx,t))
    if(t->view_src)t->data=static_cast<char*>(t->view_src->data)+t->view_offs;
  output.zero_();
  TORCH_CHECK(ggml_graph_compute(plan->graph,&plan->compute)==GGML_STATUS_SUCCESS,"GGML compute");
  return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}
at::Tensor affinity() {
  auto rows=at::empty({at::get_num_threads(),3},at::TensorOptions().dtype(at::kLong));
  #pragma omp parallel num_threads(at::get_num_threads())
  {
    auto r=rows.data_ptr<int64_t>()+omp_get_thread_num()*3;
    cpu_set_t mask; CPU_ZERO(&mask);sched_getaffinity(0,sizeof(mask),&mask);
    r[0]=sched_getcpu();r[1]=CPU_COUNT(&mask);r[2]=omp_get_num_threads();
  }
  return rows;
}
int64_t growth(){return reservations;}
void release(){plans.clear();}
std::tuple<at::Tensor,at::Tensor,double> run_core_out(
    const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& g,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,const at::Tensor& output) {
  TORCH_CHECK(idx.device().is_cpu()&&idx.scalar_type()==at::kInt&&idx.is_contiguous()
    &&idx.numel()==1,"llama prefill study requires one active sequence");
  TORCH_CHECK(cu.device().is_cpu()&&cu.scalar_type()==at::kInt&&cu.is_contiguous()
    &&cu.numel()==2&&cu.data_ptr<int>()[0]==0&&cu.data_ptr<int>()[1]==q.size(0),"B1 boundaries");
  const int slot=idx.data_ptr<int>()[0];
  TORCH_CHECK(state.dim()==4&&slot>=0&&slot<state.size(0),"active state slot");
  auto selected=state.narrow(0,slot,1);
  // Missing shapes may be created by untimed serving warmup only. Main request
  // counters require zero growth; no layer-specific plan or scratch allocation.
  reserve(q,k,v,g,beta,selected,output,at::get_num_threads());
  double ms=run_out(q,k,v,g,beta,selected,output,at::get_num_threads());
  return {output,state,ms};
}
}
#define KDA_REGISTER(ns,m) TORCH_LIBRARY(ns,m)
KDA_REGISTER(KDA_LLAMA_NAMESPACE,m) {
  m.def("reserve(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, Tensor output, int threads) -> ()",KDA_LLAMA_NAMESPACE::reserve);
  m.def("run_out(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, Tensor(b!) output, int threads) -> float",KDA_LLAMA_NAMESPACE::run_out);
  m.def("affinity() -> Tensor",KDA_LLAMA_NAMESPACE::affinity);
  m.def("growth() -> int",KDA_LLAMA_NAMESPACE::growth);
  m.def("release() -> ()",KDA_LLAMA_NAMESPACE::release);
  m.def("run_core_out(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, Tensor idx, Tensor cu, Tensor(b!) output) -> (Tensor, Tensor, float)",KDA_LLAMA_NAMESPACE::run_core_out);
}
