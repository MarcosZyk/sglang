
// The frozen mathematical helpers above remain unchanged.
struct WorkLane {int n,h,v0,rv,head=-1,rank=0,members=1;};
struct alignas(64) SharedBarrier {
 std::atomic<int> arrived{0},epoch{0};
 void wait(int members) {
  if(members==1)return;
  int seen=epoch.load(std::memory_order_acquire);
  if(arrived.fetch_add(1,std::memory_order_acq_rel)==members-1) {
   arrived.store(0,std::memory_order_relaxed);epoch.store(seen+1,std::memory_order_release);
  } else {while(epoch.load(std::memory_order_acquire)==seen)_mm_pause();}
 }
};
struct alignas(64) SlotState {
 std::atomic<int> epoch{-1},done{4};
};
struct alignas(64) HeadState {
 int n=0,h=0,chunks=0,windows=0;
 std::atomic<int> next{0};std::atomic_flag busy=ATOMIC_FLAG_INIT;
 SlotState slots[2];
};
struct alignas(64) LaneState {
 std::atomic<int> next{0};std::atomic_flag busy=ATOMIC_FLAG_INIT;
};
struct ScheduleScratch {
 std::vector<WorkLane> private_lanes,heads;
 std::unique_ptr<HeadState[]> producer;
 std::unique_ptr<LaneState[]> consumer;
 std::unique_ptr<Prepared[]> buffers;
 size_t head_capacity=0,buffer_capacity=0,barrier_capacity=0;
 std::unique_ptr<SharedBarrier[]> barriers;
 std::atomic<int> complete{0};
 template<class T> void clear_reserve(std::vector<T>& v,size_t count) {
  if(v.capacity()<count){v.reserve(count);scratch_grew();}
  v.clear();
 }
 void ensure(size_t head_count,int W) {
  if(head_count>head_capacity) {
   producer=std::make_unique<HeadState[]>(head_count);
   consumer=std::make_unique<LaneState[]>(head_count*4);
   head_capacity=head_count;scratch_grew(2);
  }
  if(head_count*2*W>buffer_capacity) {
   buffers=std::make_unique<Prepared[]>(head_count*2*W);
   buffer_capacity=head_count*2*W;scratch_grew();
  }
  complete.store(0,std::memory_order_relaxed);
 }
};
thread_local ScheduleScratch schedule_scratch;

using AdaptiveResult=std::tuple<at::Tensor,at::Tensor,c10::optional<at::Tensor>>;
AdaptiveResult adaptive(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
 const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
 const at::Tensor& indices,const at::Tensor& cu,int64_t policy,int64_t window,bool profile) {
 TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&g.device().is_cpu()&&
             beta.device().is_cpu()&&states.device().is_cpu()&&indices.device().is_cpu()&&cu.device().is_cpu(),"CPU");
 TORCH_CHECK(q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.stride(2)==1&&
             k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&k.scalar_type()==at::kBFloat16&&
             v.scalar_type()==at::kBFloat16&&k.stride(2)==1&&v.stride(2)==1,"BF16 q/k/v [T,H,128]");
 const int64_t T=q.size(0),H=q.size(1),N=indices.numel();
 TORCH_CHECK(g.scalar_type()==at::kFloat&&g.sizes()==q.sizes()&&g.is_contiguous()&&
             beta.scalar_type()==at::kFloat&&beta.sizes()==at::IntArrayRef({T,H})&&beta.is_contiguous(),"activated gate/beta");
 TORCH_CHECK(states.scalar_type()==at::kFloat&&states.dim()==4&&states.size(1)==H&&
             states.size(2)==D&&states.size(3)==D&&states.is_contiguous(),"state [slot,H,V,K]");
 TORCH_CHECK(indices.scalar_type()==at::kInt&&indices.is_contiguous()&&
             cu.scalar_type()==at::kInt&&cu.is_contiguous()&&cu.numel()==N+1,"int32 metadata");
 TORCH_CHECK(policy>=1&&policy<=4&&window>=1&&window<=16,"policy1..4 window1..16");
 const auto* ip=indices.data_ptr<int>();const auto* cp=cu.data_ptr<int>();
 TORCH_CHECK(cp[0]==0&&cp[N]==T,"cu covers tokens");
 auto& ws=schedule_scratch;ws.clear_reserve(ws.heads,N*H);
 for(int n=0;n<N;++n) {
  TORCH_CHECK(cp[n]>=0&&cp[n]<=cp[n+1]&&ip[n]>=-1&&ip[n]<states.size(0),"slot/boundaries");
  for(int j=0;j<n;++j)TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"duplicate live state slot");
  if(ip[n]>=0&&cp[n]<cp[n+1])for(int h=0;h<H;++h)ws.heads.push_back({n,h,0,D});
 }
 auto output=kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);
 const int P=at::get_num_threads(),W=int(window),live=int(ws.heads.size());
 TORCH_CHECK(P>0,"threads");
 auto metrics=profile?at::zeros({P,12},q.options().dtype(at::kDouble)):at::Tensor();
 if(live==0)return {output,states,profile?c10::optional<at::Tensor>(metrics):c10::nullopt};
 ws.clear_reserve(ws.private_lanes,size_t(live)*4);
 if(policy!=3) {
  const int base=policy==1?1:std::max(1,std::min(4,P/live));
  const int extra=policy==1?0:std::max(0,std::min(live,P-base*live));
  for(int a=0;a<live;++a) {
   const int members=std::min(4,base+(a<extra));
   const int blocks=D/16,b=blocks/members,r=blocks%members;
   int v0=0;
   for(int rank=0;rank<members;++rank) {
    int rv=(b+(rank<r))*16;auto h=ws.heads[a];
    ws.private_lanes.push_back({h.n,h.h,v0,rv,a,rank,members});v0+=rv;
   }
   TORCH_CHECK(v0==D,"complete value partition");
  }
 } else {
  ws.ensure(live,W);
  for(int a=0;a<live;++a) {
   auto& h=ws.producer[a];h.n=ws.heads[a].n;h.h=ws.heads[a].h;
   h.chunks=(cp[h.n+1]-cp[h.n]+C-1)/C;h.windows=(h.chunks+W-1)/W;
   h.next.store(0,std::memory_order_relaxed);h.busy.clear(std::memory_order_relaxed);
   for(auto& s:h.slots){s.epoch.store(-1,std::memory_order_relaxed);s.done.store(4,std::memory_order_relaxed);}
   for(int l=0;l<4;++l) {
    auto& lane=ws.consumer[a*4+l];lane.next.store(0,std::memory_order_relaxed);lane.busy.clear(std::memory_order_relaxed);
   }
  }
 }
 if(policy==4) {
  ws.ensure(live,W);
  if(size_t(live)>ws.barrier_capacity) {
   ws.barriers=std::make_unique<SharedBarrier[]>(live);
   ws.barrier_capacity=live;scratch_grew();
  }
  for(int a=0;a<live;++a) {
   ws.barriers[a].arrived.store(0,std::memory_order_relaxed);
   ws.barriers[a].epoch.store(0,std::memory_order_relaxed);
  }
 }
 const BF* qp=q.data_ptr<BF>();const BF* kp=k.data_ptr<BF>();const BF* vp=v.data_ptr<BF>();
 const float* gp=g.data_ptr<float>();const float* bp=beta.data_ptr<float>();
 float* sp=states.data_ptr<float>();BF* op=output.data_ptr<BF>();
 const auto qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1),vs=v.stride(0),vh=v.stride(1);
 int actual_workers=0;
 #pragma omp parallel num_threads(P)
 {
  const int tid=omp_get_thread_num();
  #pragma omp single
  actual_workers=omp_get_num_threads();
  ScopedFTZ ftz;
  auto& scratch=reusable_worker;auto& prep=scratch.prep;
  int64_t prepare_chunks=0,consume_chunks=0,producer_jobs=0,consumer_jobs=0,scans=0,idle=0;
  double preparation_ms=0,consumption_ms=0;
  const double started=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
  if(policy!=3) {
   scratch.private_prepared.ensure(W);
   auto* prepared=scratch.private_prepared.data();
   for(size_t task=tid;task<ws.private_lanes.size();task+=P) {
    auto lane=ws.private_lanes[task];auto& rows=scratch.row_work(lane.rv);
    float* state=sp+(int64_t(ip[lane.n])*H+lane.h)*D*D+int64_t(lane.v0)*D;
    const int chunks=(cp[lane.n+1]-cp[lane.n]+C-1)/C;
    for(int first=0;first<chunks;first+=W) {
     int wc=std::min(W,chunks-first);
     if(policy==4)prepared=ws.buffers.get()+(int64_t(lane.head)*2+((first/W)&1))*W;
     double begin=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
     for(int c=policy==4?lane.rank:0;c<wc;c+=policy==4?lane.members:1) {
      int64_t start=int64_t(cp[lane.n])+(first+c)*C;
      int m=std::min<int64_t>(C,cp[lane.n+1]-start);
      prepare(prepared[c],prep,qp,kp,gp,bp,start,m,lane.h,H,qs,qh,ks,kh);
     }
     if(profile){prepare_chunks+=policy==4?(wc+lane.members-1-lane.rank)/lane.members:wc;producer_jobs++;preparation_ms+=(kda_cache_vecnorm_prefill::flow_stamp()-begin)*1e-6;}
     if(policy==4) {
      const double waiting=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
      ws.barriers[lane.head].wait(lane.members);
      if(profile)idle+=int64_t(kda_cache_vecnorm_prefill::flow_stamp()-waiting);
     }
     begin=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
     for(int c=0;c<wc;++c) {
      int64_t start=int64_t(cp[lane.n])+(first+c)*C;int m=std::min<int64_t>(C,cp[lane.n+1]-start);
      consume(prepared[c],rows,op,state,vp,bp,start,m,lane.h,lane.v0,lane.rv,H,vs,vh);
     }
     if(profile){consume_chunks+=wc;consumer_jobs++;consumption_ms+=(kda_cache_vecnorm_prefill::flow_stamp()-begin)*1e-6;}
    }
   }
  } else {
   auto& rows=scratch.row_work(32);
   int cursor=tid%(live*5);
   while(ws.complete.load(std::memory_order_acquire)<live*4) {
    int job=cursor;cursor=(cursor+1)%(live*5);bool ran=false;
    if(profile)scans++;
    if(job<live) {
     auto& h=ws.producer[job];int w=h.next.load(std::memory_order_acquire);
     if(w<h.windows&&h.slots[w&1].done.load(std::memory_order_acquire)==4&&
        !h.busy.test_and_set(std::memory_order_acquire)) {
      w=h.next.load(std::memory_order_relaxed);auto& slot=h.slots[w&1];
      if(w<h.windows&&slot.done.load(std::memory_order_acquire)==4) {
       const int first=w*W,wc=std::min(W,h.chunks-first);
       auto* prepared=ws.buffers.get()+(int64_t(job)*2+(w&1))*W;
       const double begin=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
       for(int c=0;c<wc;++c) {
        int64_t start=int64_t(cp[h.n])+(first+c)*C;int m=std::min<int64_t>(C,cp[h.n+1]-start);
        prepare(prepared[c],prep,qp,kp,gp,bp,start,m,h.h,H,qs,qh,ks,kh);
       }
       if(profile){prepare_chunks+=wc;producer_jobs++;preparation_ms+=(kda_cache_vecnorm_prefill::flow_stamp()-begin)*1e-6;}
       slot.done.store(0,std::memory_order_relaxed);slot.epoch.store(w,std::memory_order_release);
       h.next.store(w+1,std::memory_order_release);ran=true;
      }
      h.busy.clear(std::memory_order_release);
     }
    } else {
     const int lid=job-live,head=lid/4,rank=lid%4;
     auto& h=ws.producer[head];auto& lane=ws.consumer[lid];
     int w=lane.next.load(std::memory_order_acquire);
     if(w<h.windows&&h.slots[w&1].epoch.load(std::memory_order_acquire)==w&&
        !lane.busy.test_and_set(std::memory_order_acquire)) {
      w=lane.next.load(std::memory_order_relaxed);auto& slot=h.slots[w&1];
      if(w<h.windows&&slot.epoch.load(std::memory_order_acquire)==w) {
       const int first=w*W,wc=std::min(W,h.chunks-first);
       auto* prepared=ws.buffers.get()+(int64_t(head)*2+(w&1))*W;
       float* state=sp+(int64_t(ip[h.n])*H+h.h)*D*D+int64_t(rank*32)*D;
       const double begin=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
       for(int c=0;c<wc;++c) {
        int64_t start=int64_t(cp[h.n])+(first+c)*C;int m=std::min<int64_t>(C,cp[h.n+1]-start);
        consume(prepared[c],rows,op,state,vp,bp,start,m,h.h,rank*32,32,H,vs,vh);
       }
       if(profile){consume_chunks+=wc;consumer_jobs++;consumption_ms+=(kda_cache_vecnorm_prefill::flow_stamp()-begin)*1e-6;}
       lane.next.store(w+1,std::memory_order_release);
       slot.done.fetch_add(1,std::memory_order_acq_rel);
       if(w+1==h.windows)ws.complete.fetch_add(1,std::memory_order_acq_rel);
       ran=true;
      }
      lane.busy.clear(std::memory_order_release);
     }
    }
    if(!ran){if(profile)idle++;_mm_pause();}
    else cursor=(job+P)%(live*5);
   }
  }
  at::native::cpublas::brgemm_release();
  if(profile) {
   auto* row=metrics.data_ptr<double>()+tid*12;
   cpu_set_t affinity;CPU_ZERO(&affinity);sched_getaffinity(0,sizeof(affinity),&affinity);
   row[0]=sched_getcpu();row[1]=CPU_COUNT(&affinity);row[2]=prepare_chunks;row[3]=consume_chunks;
   row[4]=producer_jobs;row[5]=consumer_jobs;row[6]=scans;row[7]=idle;
   row[8]=preparation_ms;row[9]=consumption_ms;
   row[10]=(kda_cache_vecnorm_prefill::flow_stamp()-started)*1e-6;row[11]=policy;
  }
 }
 TORCH_CHECK(actual_workers==P,"OpenMP budget mismatch");
 return {output,states,profile?c10::optional<at::Tensor>(metrics):c10::nullopt};
}
int64_t growth(){return scratch_growths.load(std::memory_order_relaxed);}
} // namespace kda_budget_team
TORCH_LIBRARY(kda_budget_team,m) {
 m.def("forward(Tensor q, Tensor k, Tensor v, Tensor activated_gate, Tensor beta, Tensor(a!) state, Tensor indices, Tensor cu, int policy, int window=8, bool profile=False) -> (Tensor, Tensor(a!), Tensor?)");
 m.def("growth() -> int");m.impl("growth",kda_budget_team::growth);
}
TORCH_LIBRARY_IMPL(kda_budget_team,CPU,m) {m.impl("forward",kda_budget_team::adaptive);}
