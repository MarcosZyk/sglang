// Experimental C32 intra-head cooperative prefill. Appended to the frozen
// vector-normalized kda_cache source; production routing stays unchanged.
#include <atomic>
#include <numeric>

namespace kda_cache_team {
constexpr int C=32;
using Result=std::tuple<at::Tensor,at::Tensor>;
using FullResult=std::tuple<at::Tensor,at::Tensor,at::Tensor>;

struct alignas(64) Prepared {
  BF rb[2*C*D];
  BF coeff[C*C];
  float a[C*C];
  BF wb[C*D];
  alignas(64) float tail[D];
};
static_assert(sizeof(Prepared)%64==0);

#ifdef AMX_KDA_SCRATCH_AUDIT
std::atomic<int64_t> scratch_growths{0};
#endif
inline void scratch_grew(int64_t count=1) {
#ifdef AMX_KDA_SCRATCH_AUDIT
  scratch_growths.fetch_add(count,std::memory_order_relaxed);
#endif
}
struct Workspace {
  std::unique_ptr<Prepared[]> buffers;
  size_t capacity=0;
  void ensure(size_t count) {
    if(count>capacity) { buffers.reset(new Prepared[count]); capacity=count; scratch_grew(); }
  }
  Prepared* data() { return buffers.get(); }
};
// C is fixed. Keep one RowWork for each supported RV so alternating pv
// does not resize scratch or reinterpret stale leading dimensions.
struct WorkerScratch {
  kda_cache_vecnorm_prefill::PrepWork prep{C};
  std::array<std::unique_ptr<kda_cache_vecnorm_prefill::RowWork>,3> rows;
  Workspace private_prepared;
  WorkerScratch() { scratch_grew(4); }
  kda_cache_vecnorm_prefill::RowWork& row_work(int RV) {
    const int slot=RV==128?0:(RV==64?1:2);
    if(!rows[slot]) {
      rows[slot]=std::make_unique<kda_cache_vecnorm_prefill::RowWork>(C,RV);
      scratch_grew(6); // RowWork object plus its five vector buffers.
    }
    return *rows[slot];
  }
};
thread_local WorkerScratch reusable_worker;

struct alignas(64) TeamBarrier {
  std::atomic<int> arrived{0}, generation{0};
  void wait(int participants,double* waited_ns) {
    const double start=waited_ns?kda_cache_vecnorm_prefill::flow_stamp():0;
    const int seen=generation.load(std::memory_order_acquire);
    if(arrived.fetch_add(1,std::memory_order_acq_rel)==participants-1) {
      arrived.store(0,std::memory_order_relaxed);
      generation.store(seen+1,std::memory_order_release);
    } else {
      while(generation.load(std::memory_order_acquire)==seen) _mm_pause();
    }
    if(waited_ns)*waited_ns+=kda_cache_vecnorm_prefill::flow_stamp()-start;
  }
};

struct CallScratch {
  Workspace prepared;
  std::vector<int64_t> chunks;
  std::vector<int> cpus,domain,team_of,rank_of,order;
  std::unique_ptr<TeamBarrier[]> barriers;
  int barrier_capacity=0;
  template<class T> void resize(std::vector<T>& v,size_t count) {
    if(v.capacity()<count) { v.reserve(count); scratch_grew(); }
    v.resize(count);
  }
  void workers(int P,int pv,int scope) {
    resize(cpus,P);resize(domain,P);resize(team_of,P);resize(rank_of,P);resize(order,P);
    std::fill(cpus.begin(),cpus.end(),-1);
    std::fill(domain.begin(),domain.end(),-1);
    std::fill(team_of.begin(),team_of.end(),-1);
    std::fill(rank_of.begin(),rank_of.end(),-1);
    if(scope==0) {
      const int teams=P/pv;
      if(teams>barrier_capacity) {
        barriers.reset(new TeamBarrier[teams]);barrier_capacity=teams;scratch_grew();
      }
      // Previous call has left its synchronous OpenMP region before reset.
      for(int t=0;t<teams;++t) {
        barriers[t].arrived.store(0,std::memory_order_relaxed);
        barriers[t].generation.store(0,std::memory_order_relaxed);
      }
    }
  }
};
thread_local CallScratch reusable_call;

inline void prepare(Prepared& dst,kda_cache_vecnorm_prefill::PrepWork& z,
                    const BF* qp,const BF* kp,const float* gp,const float* bet,
                    int64_t start,int m,int h,int64_t H,int64_t qs,int64_t qh,
                    int64_t ks,int64_t kh) {
  for(int i=0;i<m;++i)
    norm_row_vecnorm(z.q.data()+int64_t(i)*D,z.k.data()+int64_t(i)*D,
                     z.alpha.data()+int64_t(i)*D,
                     qp+(start+i)*qs+h*qh,kp+(start+i)*ks+h*kh,
                     gp+((start+i)*H+h)*D);
  alignas(64) float cumulative[D];
  std::fill(cumulative,cumulative+D,1.f);
  kc_incoming_bf16(dst.rb,z.q.data(),z.k.data(),z.alpha.data(),m,cumulative);
  std::fill(z.coeff.begin(),z.coeff.end(),0.f);
  kc_coeff_regs(z.coeff.data(),dst.a,z.q.data(),z.k.data(),z.alpha.data(),
                bet+start*H,m,C,H,h);
  for(int p=0;p<C*C;p+=16)
    _mm256_storeu_si256((__m256i*)(dst.coeff+p),
      (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.coeff.data()+p)));
  std::fill(dst.tail,dst.tail+D,1.f);
  paired_weight(dst.wb,z.k.data(),z.alpha.data(),m,D,dst.tail);
  const int padded_pairs=((m+1)/2)*2;
  std::fill(dst.wb+int64_t(padded_pairs)*D,dst.wb+int64_t(C)*D,BF(0));
}

inline void solve32(float* delta,const float* a,const float* inter,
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
inline void solve64(float* delta,const float* a,const float* inter,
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

inline void consume(const Prepared& p,kda_cache_vecnorm_prefill::RowWork& z,
                    BF* op,float* state,const BF* vp,const float* bet,
                    int64_t start,int m,int h,int v0,int RV,int64_t H,
                    int64_t vs,int64_t vh) {
  kda_cache_vecnorm_prefill::pack_state_rows(z.state_b.data(),state,RV);
  at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
      p.rb,z.state_b.data(),z.inter.data());
  const BF* values=vp+start*vs+h*vh+v0;
  const float* beta=bet+start*H;
  if(RV==128)
    kc_solve_128(z.delta.data(),p.a,z.inter.data(),values,beta,m,C,vs,H,h);
  else if(RV==64)solve64(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  else solve32(z.delta.data(),p.a,z.inter.data(),values,beta,m,vs,H,h);
  std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);
  pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);
  at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
      p.coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);
  for(int i=0;i<m;++i)for(int d=0;d<RV;d+=16)
    _mm256_storeu_si256((__m256i*)(op+((start+i)*H+h)*D+v0+d),
      (__m256i)_mm512_cvtneps_pbh(
        _mm512_loadu_ps(z.inter.data()+int64_t(m+i)*RV+d)));
  blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);
  for(int r=0;r<RV;++r)for(int d=0;d<D;d+=16)
    _mm512_storeu_ps(state+int64_t(r)*D+d,
      _mm512_mul_ps(_mm512_loadu_ps(state+int64_t(r)*D+d),
                    _mm512_load_ps(p.tail+d)));
  at::native::cpublas::brgemm(RV,D,C,C,D,D,true,z.delta_t.data(),p.wb,state);
}

// scope: 0=domain-paired team, 1=global. prep_mode: 0=shared, 1=private W1, 2=private window.
// Instrumentation is a separate entrypoint, never used in latency comparisons.
FullResult execute(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                   const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                   const at::Tensor& indices,const at::Tensor& cu,
                   int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                   int64_t prep_mode,int64_t output_mode,bool reuse_workspace,
                   bool profile) {
  TORCH_CHECK(q.device().is_cpu()&&k.device().is_cpu()&&v.device().is_cpu()&&
              g.device().is_cpu()&&beta.device().is_cpu()&&states.device().is_cpu()&&
              indices.device().is_cpu()&&cu.device().is_cpu(),"CPU tensors required");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D&&q.stride(2)==1&&
              k.sizes()==q.sizes()&&v.sizes()==q.sizes()&&
              k.scalar_type()==at::kBFloat16&&v.scalar_type()==at::kBFloat16&&
              k.stride(2)==1&&v.stride(2)==1,"q/k/v BF16 [T,H,128]");
  const int64_t T=q.size(0),H=q.size(1),N=indices.numel();
  TORCH_CHECK(g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous()&&
              beta.scalar_type()==at::kFloat&&beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H&&
              beta.is_contiguous(),"g/beta FP32 contiguous");
  TORCH_CHECK(states.scalar_type()==at::kFloat&&states.dim()==4&&
              states.size(1)==H&&states.size(2)==D&&states.size(3)==D&&
              states.is_contiguous(),"state FP32 [slot,H,128,128]");
  TORCH_CHECK(indices.scalar_type()==at::kInt&&indices.is_contiguous()&&
              cu.scalar_type()==at::kInt&&cu.is_contiguous()&&cu.numel()==N+1,
              "indices/cu int32");
  TORCH_CHECK(chunk==C&&(pv==1||pv==2||pv==4)&&window>=1&&window<=16&&
              (scope==0||scope==1)&&(prep_mode>=0&&prep_mode<=2)&&
              (scope==0||prep_mode==0)&&(prep_mode!=1||window==1)&&
              output_mode>=0&&output_mode<=2,"C32, pv1/2/4, valid window/scope/prep/output");
  const auto* ip=indices.data_ptr<int32_t>();
  const auto* cp=cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0]==0&&cp[N]==T,"cu covers tokens");
  CallScratch local_call;
  CallScratch& call=reuse_workspace?reusable_call:local_call;
  call.resize(call.chunks,N);
  auto& chunks=call.chunks;
  int64_t max_chunks=0;
  for(int64_t n=0;n<N;++n) {
    TORCH_CHECK(ip[n]>=-1&&ip[n]<states.size(0)&&cp[n]>=0&&cp[n]<=cp[n+1],
                "valid slots/cu");
    for(int64_t j=0;j<n;++j)
      TORCH_CHECK(ip[n]<0||ip[n]!=ip[j],"duplicate live slot");
    chunks[n]=ip[n]<0?0:(int64_t(cp[n+1])-cp[n]+C-1)/C;
    max_chunks=std::max(max_chunks,chunks[n]);
  }
  kda_cache_vecnorm_reference::OutputScope output_scope{int(output_mode)};
  auto output=kda_cache_vecnorm_reference::flow_empty_output(q,indices,cu);
  int P=at::get_num_threads();
  TORCH_CHECK(P>=pv,"worker count below pv");
  at::Tensor metrics=profile?at::zeros({P,9},q.options().dtype(at::kDouble)):at::Tensor();
  if(max_chunks==0||H==0)return {output,states,metrics};

  const BF* qp=q.data_ptr<BF>();const BF* kp=k.data_ptr<BF>();
  const BF* vp=v.data_ptr<BF>();const float* gp=g.data_ptr<float>();
  const float* bet=beta.data_ptr<float>();float* sp=states.data_ptr<float>();
  BF* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0),qh=q.stride(1),ks=k.stride(0),kh=k.stride(1);
  const int64_t vs=v.stride(0),vh=v.stride(1);
  const int RV=D/int(pv),W=int(window);
  const int64_t heads=N*H;
  const int64_t max_slots=scope==0?(P/int(pv))*2*W:heads*2*W;
  auto& ws=call.prepared;
  if(prep_mode==0)ws.ensure(max_slots);
  call.workers(P,int(pv),int(scope));
  auto& cpus=call.cpus;auto& domain=call.domain;
  auto& team_of=call.team_of;auto& rank_of=call.rank_of;auto& order=call.order;
  auto& barriers=call.barriers;
  int actual_workers=0,team_count=0;

#pragma omp parallel num_threads(P)
  {
    const int tid=omp_get_thread_num();
    const int actual=omp_get_num_threads();
    const int cpu=sched_getcpu();
    cpus[tid]=cpu;domain[tid]=cpu>=0&&cpu<120?cpu/40:cpu;
#pragma omp barrier
#pragma omp single
    {
      actual_workers=actual;
      if(scope==0) {
        std::iota(order.begin(),order.begin()+actual,0);
        std::sort(order.begin(),order.begin()+actual,[&](int a,int b){
          if(domain[a]!=domain[b])return domain[a]<domain[b];
          return cpus[a]<cpus[b];
        });
        team_count=actual/int(pv);
        for(int i=0;i<team_count*pv;++i) {
          team_of[order[i]]=i/int(pv);
          rank_of[order[i]]=i%int(pv);
        }
      }
    }
    ScopedFTZ denormal_scope;
    std::unique_ptr<WorkerScratch> local_worker;
    if(!reuse_workspace)local_worker=std::make_unique<WorkerScratch>();
    WorkerScratch& scratch=reuse_workspace?reusable_worker:*local_worker;
    auto& prep=scratch.prep;
    auto& rows=scratch.row_work(RV);
    if(prep_mode!=0)scratch.private_prepared.ensure(prep_mode==1?1:W);
    Prepared* private_prep=scratch.private_prepared.data();
    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
    if(scope==0&&team_of[tid]>=0) {
      const int team=team_of[tid],rank=rank_of[tid];
      for(int64_t task=team;task<heads;task+=team_count) {
        const int64_t n=task/H;const int h=int(task%H);
        if(chunks[n]==0)continue;
        const int64_t total=chunks[n];
        float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
        if(prep_mode==1) {
          for(int64_t c=0;c<total;++c) {
            const int64_t start=int64_t(cp[n])+c*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            prepare(*private_prep,prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
            if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            const double t1=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(*private_prep,rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh);
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t1;
          }
        } else if(prep_mode==2) {
          // Private window: duplicate preparation, then consume in time order.
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(private_window[c],prep,qp,kp,gp,bet,start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(private_window[c],rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh);
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
        } else {
          for(int64_t first=0;first<total;first+=W) {
            const int wc=int(std::min<int64_t>(W,total-first));
            const int slot=int((first/W)&1);
            for(int c=rank;c<wc;c+=pv) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              prepare(ws.data()[(team*2+slot)*W+c],prep,qp,kp,gp,bet,
                      start,m,h,H,qs,qh,ks,kh);
              if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
            barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
            for(int c=0;c<wc;++c) {
              const int64_t start=int64_t(cp[n])+(first+c)*C;
              const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
              const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
              consume(ws.data()[(team*2+slot)*W+c],rows,op,state,
                      vp,bet,start,m,h,rank*RV,RV,H,vs,vh);
              if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
            }
          }
          // Both ranks finish this head before its buffers serve another head.
          barriers[team].wait(int(pv),profile?&wait_ns:nullptr);
        }
      }
    } else if(scope==1) {
      for(int64_t first=0;first<max_chunks;first+=W) {
        const int slot=int((first/W)&1);
        for(int64_t job=tid;job<heads*W;job+=actual) {
          const int64_t task=job/W;const int c=int(job%W);
          const int64_t n=task/H;const int h=int(task%H);
          if(first+c>=chunks[n])continue;
          const int64_t start=int64_t(cp[n])+(first+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
          prepare(ws.data()[(task*2+slot)*W+c],prep,qp,kp,gp,bet,
                  start,m,h,H,qs,qh,ks,kh);
          if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
        }
        const double wb=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
#pragma omp barrier
        if(profile)wait_ns+=kda_cache_vecnorm_prefill::flow_stamp()-wb;
        for(int64_t job=tid;job<heads*pv;job+=actual) {
          const int64_t task=job/pv;const int rank=int(job%pv);
          const int64_t n=task/H;const int h=int(task%H);
          if(first>=chunks[n])continue;
          float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(rank*RV)*D;
          const int wc=int(std::min<int64_t>(W,chunks[n]-first));
          for(int c=0;c<wc;++c) {
            const int64_t start=int64_t(cp[n])+(first+c)*C;
            const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
            const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;
            consume(ws.data()[(task*2+slot)*W+c],rows,op,state,
                    vp,bet,start,m,h,rank*RV,RV,H,vs,vh);
            if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
    if(profile) {
      double* row=metrics.data_ptr<double>()+tid*9;
      cpu_set_t affinity;CPU_ZERO(&affinity);sched_getaffinity(0,sizeof(affinity),&affinity);
      row[0]=cpu;row[1]=domain[tid];row[2]=team_of[tid];row[3]=rank_of[tid];
      row[4]=prep_ns*1e-6;row[5]=consume_ns*1e-6;row[6]=wait_ns*1e-6;
      row[7]=(kda_cache_vecnorm_prefill::flow_stamp()-loop_start)*1e-6;
      row[8]=CPU_COUNT(&affinity);
    }
  }
  TORCH_CHECK(actual_workers==P,"OpenMP worker count differs from PyTorch thread budget");
  return {output,states,metrics};
}
Result prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
               const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
               const at::Tensor& indices,const at::Tensor& cu,
               int64_t chunk,int64_t pv,int64_t window,int64_t scope,
               int64_t prep_mode,int64_t output_mode,bool reuse_workspace) {
  auto r=execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,false);
  return {std::get<0>(r),std::get<1>(r)};
}
FullResult profile_prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
                           const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,
                           const at::Tensor& indices,const at::Tensor& cu,
                           int64_t chunk,int64_t pv,int64_t window,int64_t scope,
                           int64_t prep_mode,int64_t output_mode,bool reuse_workspace) {
  return execute(q,k,v,g,beta,states,indices,cu,
                 chunk,pv,window,scope,prep_mode,output_mode,reuse_workspace,true);
}
} // namespace kda_cache_team
TORCH_LIBRARY(kda_cache_team,m) {
  m.def("prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace) -> (Tensor, Tensor(a!))");
  m.def("profile_prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int pv, int window, int scope, int prep_mode, int output_mode, bool reuse_workspace) -> (Tensor, Tensor(a!), Tensor)");
}
TORCH_LIBRARY_IMPL(kda_cache_team,CPU,m) {
  m.impl("prefill",kda_cache_team::prefill);
  m.impl("profile_prefill",kda_cache_team::profile_prefill);
}
