// Opt-in ablation executor. Full-head and private value slices share one executor.
namespace kda_prefill_ablation {
std::atomic<int64_t> growths{0};
template<int C,int RV=D> struct Worker {
  kda_cache_vecnorm_prefill::PrepWork prep{C};
  kda_cache_vecnorm_prefill::RowWork row{C,RV};
  std::unique_ptr<kda_prefill_core::Prepared<C>[]> prepared;
  std::unique_ptr<kda_prefill_core::ReferenceWork<C>> reference;
  size_t capacity=0;
  Worker(){growths.fetch_add(10,std::memory_order_relaxed);}
  void ensure(int W,bool needs_reference) {
    if(size_t(W)>capacity) {
      prepared.reset(new kda_prefill_core::Prepared<C>[W]);capacity=W;
      growths.fetch_add(1,std::memory_order_relaxed);
    }
    if(needs_reference&&!reference) {
      reference=std::make_unique<kda_prefill_core::ReferenceWork<C>>(RV);
      growths.fetch_add(7,std::memory_order_relaxed);
    }
  }
};
template<int C,int RV=D> Worker<C,RV>& worker() {static thread_local Worker<C,RV> value;return value;}
using Result=std::tuple<at::Tensor,at::Tensor,double>;
inline int64_t ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
    std::chrono::steady_clock::now().time_since_epoch()).count();
}
template<int C,bool Reg,bool Producer,bool MergeIncoming,bool Profile,int Parts=1,bool Compact=false>
Result execute(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
    const at::Tensor& indices,const at::Tensor& cu,const at::Tensor& output,
    int W,at::Tensor* audit) {
  const int64_t started=ns();
  static_assert(Parts==1||Parts==2);
  constexpr int RV=D/Parts;
  TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&
    g.device().is_cpu()&&beta.device().is_cpu()&&states.device().is_cpu()&&
    indices.device().is_cpu()&&cu.device().is_cpu()&&output.device().is_cpu(),"CPU");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.stride(2)==1&&
    k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&k.scalar_type()==at::kBFloat16&&
    v.scalar_type()==at::kBFloat16&&k.stride(2)==1&&v.stride(2)==1,"BF16 q/k/v");
  const int64_t T=q.size(0),H=q.size(1),N=indices.numel();
  TORCH_CHECK(g.scalar_type()==at::kFloat&&g.sizes()==q.sizes()&&g.is_contiguous()&&
    beta.scalar_type()==at::kFloat&&beta.sizes()==at::IntArrayRef({T,H})&&beta.is_contiguous(),
    "activated FP32 gate/beta");
  TORCH_CHECK(states.scalar_type()==at::kFloat&&states.dim()==4&&states.size(1)==H&&
    states.size(2)==D&&states.size(3)==D&&states.is_contiguous(),"FP32 canonical state");
  TORCH_CHECK(indices.scalar_type()==at::kInt&&indices.dim()==1&&indices.is_contiguous()&&
    cu.scalar_type()==at::kInt&&cu.dim()==1&&cu.is_contiguous()&&cu.numel()==N+1,"int32 metadata");
  TORCH_CHECK(output.scalar_type()==at::kBFloat16&&output.sizes()==q.sizes()&&
    output.is_contiguous()&&W>=1&&W<=16,"output/window");
  TORCH_CHECK(!output.is_alias_of(q)&&!output.is_alias_of(k)&&!output.is_alias_of(v),"output alias");
  const int* ip=indices.data_ptr<int>();const int* cp=cu.data_ptr<int>();
  TORCH_CHECK(cp[0]==0&&cp[N]==T,"cu coverage");
  for(int64_t n=0;n<N;++n) {
    TORCH_CHECK(ip[n]>=-1&&ip[n]<states.size(0)&&cp[n]>=0&&cp[n]<=cp[n+1],"slot/boundaries");
    for(int64_t j=0;j<n;++j)TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"duplicate live state");
  }
  const int P=at::get_num_threads();TORCH_CHECK(P>0&&P%Parts==0,"worker budget");
  const int owners=Compact?std::max(1,std::min<int>(P/Parts,int(N*H))):P/Parts;
  output.zero_(); // Public output initialization is common to every variant.
  const BF* qp=q.data_ptr<BF>();const BF* kp=k.data_ptr<BF>();const BF* vp=v.data_ptr<BF>();
  const float* gp=g.data_ptr<float>();const float* bp=beta.data_ptr<float>();
  float* sp=states.data_ptr<float>();BF* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),
                vs=v.stride(0),vh=v.stride(1);
  int actual=0;
  #pragma omp parallel num_threads(P)
  {
    const int tid=omp_get_thread_num();
    if(tid==0)actual=omp_get_num_threads();
    ScopedFTZ ftz;
    int64_t jobs=0,chunks_done=0,prep_ns=0,consume_ns=0,begin=0;
    if constexpr(Profile)begin=ns();
    // Interleaved P64: tid and tid+32 share a physical group. Both value
    // slices retain the A owner mapping, with no head/window-local barrier.
    const int part=Parts==1?0:tid/owners;
    for(int64_t task=Parts==1?tid:tid%owners;task<N*H && (!Compact||tid<owners*Parts);task+=owners) {
      const int64_t n=task/H;const int h=int(task%H);
      if(ip[n]<0||cp[n]==cp[n+1])continue;
      auto& ws=worker<C,RV>();ws.ensure(W,!Reg||!Producer);
      float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(part*RV)*D;
      const int64_t chunks=(int64_t(cp[n+1])-cp[n]+C-1)/C;
      for(int64_t first=0;first<chunks;first+=W) {
        const int wc=int(std::min<int64_t>(W,chunks-first));
        int64_t t=0;if constexpr(Profile)t=ns();
        for(int c=0;c<wc;++c) {
          const int64_t start=int64_t(cp[n])+(first+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          kda_prefill_core::prepare<C,Reg,Producer>(ws.prepared[c],ws.prep,
            ws.reference.get(),qp,kp,gp,bp,start,m,h,H,qs,qh,ks,kh);
        }
        if constexpr(Profile){prep_ns+=ns()-t;t=ns();}
        for(int c=0;c<wc;++c) {
          const int64_t start=int64_t(cp[n])+(first+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          kda_prefill_core::consume<C,Reg,Producer,MergeIncoming>(ws.prepared[c],ws.row,
            ws.reference.get(),op,state,vp,bp,start,m,h,part*RV,RV,H,vs,vh);
        }
        if constexpr(Profile)consume_ns+=ns()-t;
      }
      ++jobs;chunks_done+=chunks;
    }
    at::native::cpublas::brgemm_release();
    if constexpr(Profile) {
      auto* r=audit->data_ptr<int64_t>()+tid*audit->size(1);
      cpu_set_t mask;CPU_ZERO(&mask);sched_getaffinity(0,sizeof(mask),&mask);
      r[0]=sched_getcpu();r[1]=CPU_COUNT(&mask);r[2]=jobs;r[3]=chunks_done;
      r[4]=prep_ns;r[5]=consume_ns;r[6]=ns()-begin;
      if(jobs) {
        auto& ws=worker<C,RV>();
        r[7]=ws.capacity*sizeof(kda_prefill_core::Prepared<C>);
        r[8]=(12*C*D+4*C*C)+(2*D*RV+16*C*RV);
        r[9]=ws.reference?(3*C*D+D*RV)*4+(C*D+C*RV+D*RV)*2+2*D*4:0;
      }
      r[10]=C;r[11]=(Reg?1:0)|(Producer?2:0)|((MergeIncoming!=Producer)?4:0);
      if constexpr(Parts==2) {r[12]=jobs?tid%owners:-1;r[13]=jobs?part:-1;r[14]=RV;r[15]=owners;}
    }
  }
  TORCH_CHECK(actual==P,"OpenMP team budget");
  return {output,states,double(ns()-started)*1e-6};
}
template<int C,bool Profile> Result dispatch(const at::Tensor& q,const at::Tensor& k,
    const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,
    const at::Tensor& state,const at::Tensor& idx,const at::Tensor& cu,
    const at::Tensor& output,int W,int flags,at::Tensor* audit) {
  switch(flags) {
    case 0:return execute<C,false,false,false,Profile>(q,k,v,g,beta,state,idx,cu,output,W,audit);
    case 1:return execute<C,true,false,false,Profile>(q,k,v,g,beta,state,idx,cu,output,W,audit);
    case 2:return execute<C,false,true,true,Profile>(q,k,v,g,beta,state,idx,cu,output,W,audit);
    case 3:return execute<C,true,true,true,Profile>(q,k,v,g,beta,state,idx,cu,output,W,audit);
    // Mask 4 flips the legacy MergeIncoming=Producer policy; flags0..3 retain semantics.
    case 4:return execute<C,false,false,true,Profile>(q,k,v,g,beta,state,idx,cu,output,W,audit);
    case 5:return execute<C,true,false,true,Profile>(q,k,v,g,beta,state,idx,cu,output,W,audit);
    case 6:return execute<C,false,true,false,Profile>(q,k,v,g,beta,state,idx,cu,output,W,audit);
    case 7:return execute<C,true,true,false,Profile>(q,k,v,g,beta,state,idx,cu,output,W,audit);
  }
  TORCH_CHECK(false,"flags0..7");
}
template<bool Profile> Result run(const at::Tensor& q,const at::Tensor& k,
    const at::Tensor& v,const at::Tensor& g,const at::Tensor& beta,
    const at::Tensor& state,const at::Tensor& idx,const at::Tensor& cu,
    const at::Tensor& output,int64_t C,int64_t W,int64_t flags,at::Tensor* audit) {
  TORCH_CHECK(C==32||C==64,"C32/64");
  TORCH_CHECK(W>=1&&W<=16&&flags>=0&&flags<=7,"window1..16 and flags0..7");
  if(C==32)return dispatch<32,Profile>(q,k,v,g,beta,state,idx,cu,output,W,flags,audit);
  return dispatch<64,Profile>(q,k,v,g,beta,state,idx,cu,output,W,flags,audit);
}
Result run_out(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& g,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,const at::Tensor& output,
    int64_t C,int64_t W,int64_t flags) {
  return run<false>(q,k,v,g,beta,state,idx,cu,output,C,W,flags,nullptr);
}
at::Tensor audit_out(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& g,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,const at::Tensor& output,
    int64_t C,int64_t W,int64_t flags) {
  auto audit=at::zeros({at::get_num_threads(),12},at::TensorOptions().dtype(at::kLong));
  run<true>(q,k,v,g,beta,state,idx,cu,output,C,W,flags,&audit);return audit;
}
// V is the A C32/W8/register+operand policy, with two private value slices.
Result run_value_out(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& g,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,const at::Tensor& output,
    int64_t C,int64_t W,int64_t flags) {
  TORCH_CHECK(C==32&&W==8&&flags==3,"V=C32/W8/flags3/private pv2");
  if(at::get_num_threads()>64)
    return execute<32,true,true,true,false,2,true>(q,k,v,g,beta,state,idx,cu,output,W,nullptr);
  return execute<32,true,true,true,false,2>(q,k,v,g,beta,state,idx,cu,output,W,nullptr);
}
at::Tensor audit_value_out(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& g,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,const at::Tensor& output,
    int64_t C,int64_t W,int64_t flags) {
  TORCH_CHECK(C==32&&W==8&&flags==3,"V=C32/W8/flags3/private pv2");
  auto audit=at::zeros({at::get_num_threads(),16},at::TensorOptions().dtype(at::kLong));
  if(at::get_num_threads()>64)
    execute<32,true,true,true,true,2,true>(q,k,v,g,beta,state,idx,cu,output,W,&audit);
  else execute<32,true,true,true,true,2>(q,k,v,g,beta,state,idx,cu,output,W,&audit);
  return audit;
}
int64_t growth(){return growths.load(std::memory_order_relaxed);}
}
TORCH_LIBRARY(kda_prefill_ablation,m) {
  m.def("run_out(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, Tensor idx, Tensor cu, Tensor(b!) output, int chunk, int window, int flags) -> (Tensor(b!), Tensor(a!), float)");
  m.def("audit_out(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, Tensor idx, Tensor cu, Tensor(b!) output, int chunk, int window, int flags) -> Tensor");
  m.def("run_value_out(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, Tensor idx, Tensor cu, Tensor(b!) output, int chunk, int window, int flags) -> (Tensor(b!), Tensor(a!), float)");
  m.def("audit_value_out(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, Tensor idx, Tensor cu, Tensor(b!) output, int chunk, int window, int flags) -> Tensor");
  m.def("growth() -> int",kda_prefill_ablation::growth);
}
TORCH_LIBRARY_IMPL(kda_prefill_ablation,CPU,m) {
  m.impl("run_out",kda_prefill_ablation::run_out);
  m.impl("audit_out",kda_prefill_ablation::audit_out);
  m.impl("run_value_out",kda_prefill_ablation::run_value_out);
  m.impl("audit_value_out",kda_prefill_ablation::audit_value_out);
}
#ifdef AMX_SECTION3_DIAG
#include "section3_scratch.inc"
#endif
