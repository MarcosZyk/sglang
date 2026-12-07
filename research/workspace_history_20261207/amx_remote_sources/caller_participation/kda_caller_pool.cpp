#include <omp.h>
#include <sched.h>
// Experimental KDA forward cores: BF16 inputs, FP32 recurrent state [slot,H,V,K].
// All gate inputs are activated log decays, beta is activated. No backward.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <ATen/cpu/vec/vec.h>
#include <torch/library.h>
#include <immintrin.h>
#include <cmath>
#include <vector>

#include <atomic>
#include <memory>
#include <numeric>
#include <mutex>
namespace kda_caller_math_20261110 {
using BF=at::BFloat16;
constexpr int D=128;
// Scope denormal handling to this worker invocation, restoring caller MXCSR.
// Terms smaller than FP32 normal range contribute far below the accuracy gate.
struct ScopedFTZ { unsigned previous; ScopedFTZ():previous(_mm_getcsr()){_mm_setcsr(previous|0x8040);} ~ScopedFTZ(){_mm_setcsr(previous);} };

inline void norm_row(float* qn,float* kn,float* eg,const BF* q,const BF* k,const float* g){
 float qs=1e-6f,ks=1e-6f;
 for(int d=0;d<D;++d){qn[d]=float(q[d]);kn[d]=float(k[d]);qs+=qn[d]*qn[d];ks+=kn[d]*kn[d];}
 float qscale=1.f/std::sqrt(qs*float(D)),kscale=1.f/std::sqrt(ks);
 for(int d=0;d<D;d+=16){
  auto qv=_mm512_loadu_ps(qn+d),kv=_mm512_loadu_ps(kn+d);
  _mm512_storeu_ps(qn+d,_mm512_mul_ps(qv,_mm512_set1_ps(qscale)));
  _mm512_storeu_ps(kn+d,_mm512_mul_ps(kv,_mm512_set1_ps(kscale)));
  at::vec::Vectorized<float>::loadu(g+d).exp().store(eg+d);
 }
}
inline bool& executor_worker_context() { static thread_local bool value = false; return value; }
inline bool& executor_caller_dispatching() { static thread_local bool value = false; return value; }
inline std::mutex& common_dispatch_mutex() { static std::mutex mutex; return mutex; }
namespace reference {

thread_local int flow_output_mode=0; // 0=zeros,1=empty,2=page-prefault
struct OutputScope {int old;OutputScope(int mode):old(flow_output_mode){flow_output_mode=mode;}~OutputScope(){flow_output_mode=old;}};
inline at::Tensor flow_empty_output(const at::Tensor& q,const at::Tensor& indices,const at::Tensor& cu) {
 if(flow_output_mode==0)return at::zeros(q.sizes(),q.options());
 auto output=at::empty(q.sizes(),q.options());auto op=output.data_ptr<BF>();
 if(flow_output_mode==2){int64_t pages=(output.numel()+2047)/2048;
  at::parallel_for(0,pages,0,[&](int64_t lo,int64_t hi){for(int64_t page=lo;page<hi;++page)op[page*2048]=BF(0);});
 }
 auto ip=indices.data_ptr<int32_t>(),cp=cu.data_ptr<int32_t>();int64_t H=q.size(1);
 for(int64_t n=0;n<indices.numel();++n)if(ip[n]<0)
  std::fill(op+int64_t(cp[n])*H*D,op+int64_t(cp[n+1])*H*D,BF(0));
 return output;
}

} // namespace reference
} // namespace kda_caller_math_20261110

#include "clone_all_pool.inc"
#include "caller_part_pool.inc"

namespace kda_caller_decode_20261110 {
using kda_caller_math_20261110::BF;
using kda_caller_math_20261110::D;
inline thread_local int executor_kind=0;
using Result = std::tuple<at::Tensor, at::Tensor>;

// Separate parallel region + static loop is the combined parallel-for mapping,
// but scopes FTZ once per worker rather than once per row task. Each phase ends
// with the OpenMP barrier. workers=1 bypasses the OpenMP runtime completely.
template <class F>
inline void run_tasks(int64_t tasks, int workers, const F& task) {
  if (tasks == 0) return;
  if (executor_kind == 1) {
    kda_caller_all_20261110::run_tasks(workers, tasks, std::function<void(int64_t)>(task));
  } else if (executor_kind == 2) {
    kda_caller_part_20261110::run_tasks(workers, tasks, std::function<void(int64_t)>(task));
  } else {
    TORCH_CHECK(false, "isolated decoder requires an explicit executor");
  }
}

inline Result decode(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& g, const at::Tensor& beta, const at::Tensor& states,
    const at::Tensor& indices, const at::Tensor& cu,
    int64_t rows, int64_t workers, int64_t style) {
  TORCH_CHECK(
      q.device().is_cpu() && k.device().is_cpu() && v.device().is_cpu() &&
      g.device().is_cpu() && beta.device().is_cpu() && states.device().is_cpu() &&
      indices.device().is_cpu() && cu.device().is_cpu(),
      "KDA flow decode requires CPU tensors");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.dim() == 3 &&
              q.size(2) == D && q.stride(2) == 1 &&
              q.stride(0) >= 0 && q.stride(1) >= 0,
              "q: BF16 [T,H,128], contiguous channels and nonnegative strides");
  TORCH_CHECK(k.sizes() == q.sizes() && v.sizes() == q.sizes() &&
              k.scalar_type() == at::kBFloat16 &&
              v.scalar_type() == at::kBFloat16 &&
              k.stride(2) == 1 && v.stride(2) == 1 &&
              k.stride(0) >= 0 && k.stride(1) >= 0 &&
              v.stride(0) >= 0 && v.stride(1) >= 0,
              "k/v: matching BF16 shape, contiguous channels and nonnegative strides");
  const int64_t T = q.size(0), H = q.size(1);
  TORCH_CHECK(H > 0, "KDA flow decode requires at least one head");
  TORCH_CHECK(g.sizes() == q.sizes() && g.scalar_type() == at::kFloat &&
              g.is_contiguous(), "g: contiguous FP32 activated log-gate [T,H,128]");
  TORCH_CHECK(beta.scalar_type() == at::kFloat && beta.dim() == 2 &&
              beta.size(0) == T && beta.size(1) == H && beta.is_contiguous(),
              "beta: contiguous FP32 activated beta [T,H]");
  TORCH_CHECK(states.scalar_type() == at::kFloat && states.dim() == 4 &&
              states.size(1) == H && states.size(2) == D &&
              states.size(3) == D && states.is_contiguous(),
              "state: contiguous FP32 [pool,H,V=128,K=128]");
  TORCH_CHECK(indices.scalar_type() == at::kInt && indices.dim() == 1 &&
              indices.is_contiguous() && cu.scalar_type() == at::kInt &&
              cu.dim() == 1 && cu.is_contiguous() &&
              cu.numel() == indices.numel() + 1,
              "indices/cu: contiguous int32 vectors, cu has N+1 entries");
  TORCH_CHECK(rows == 128 || rows == 64 || rows == 32,
              "decode value rows must be 128,64,32");
  TORCH_CHECK(workers == 1 || workers == 4 || workers == 8 ||
              workers == 16 || workers == 32 || workers == 48 || workers == 64 || workers == 80 || workers == 96,
              "decode workers must be 1,4,8,16,32,64");
  TORCH_CHECK(style >= 0 && style <= 2,
              "decode style: 0=fused,1=normalize-once,2=readout-algebra");

  const int64_t N = indices.numel(), R = D / rows;
  const auto* ip = indices.data_ptr<int32_t>();
  const auto* cp = cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0] == 0 && int64_t(cp[N]) == T, "cu must cover all tokens");
  for (int64_t n = 0; n < N; ++n) {
    TORCH_CHECK(cp[n] >= 0 && cp[n] <= cp[n + 1] &&
                int64_t(cp[n + 1]) <= T && cp[n + 1] - cp[n] <= 16,
                "every sequence must be a short append of 0..16 tokens");
    TORCH_CHECK(ip[n] >= -1 && int64_t(ip[n]) < states.size(0),
                "state slot must be -1 or a valid committed slot");
    for (int64_t j = 0; j < n; ++j) {
      TORCH_CHECK(ip[n] < 0 || ip[n] != ip[j],
                  "live decode sequences must own distinct state slots");
    }
  }
  TORCH_CHECK(H <= std::numeric_limits<int64_t>::max() / R &&
              (N == 0 || H * R <= std::numeric_limits<int64_t>::max() / N),
              "decode task count overflow");

  // Fresh output ownership for each call. A live value-row task overwrites all
  // its token outputs; invalid slots keep zero-output semantics explicitly.
  auto output = kda_caller_math_20261110::reference::flow_empty_output(q,indices,cu);
  auto* op = output.data_ptr<BF>();
  for (int64_t n = 0; n < N; ++n) {
    if (ip[n] == -1) {
      std::fill(op + int64_t(cp[n]) * H * D,
                op + int64_t(cp[n + 1]) * H * D, BF(0));
    }
  }
  if (T == 0 || N == 0) return {output, states};

  const auto* qp = q.data_ptr<BF>();
  const auto* kp = k.data_ptr<BF>();
  const auto* vp = v.data_ptr<BF>();
  const auto* gp = g.data_ptr<float>();
  const auto* bp = beta.data_ptr<float>();
  auto* sp = states.data_ptr<float>();
  const int64_t qs = q.stride(0), qh = q.stride(1);
  const int64_t ks = k.stride(0), kh = k.stride(1);
  const int64_t vs = v.stride(0), vh = v.stride(1);
  const int nt = static_cast<int>(workers);

  // This storage is valid only within this call. The first phase completes
  // before any row task consumes it; invalid/empty sequences are never read.
  at::Tensor normalized;
  float* normalized_data = nullptr;
  if (style == 1) {
    normalized = at::empty({T, H, 3, D}, q.options().dtype(at::kFloat));
    normalized_data = normalized.data_ptr<float>();
    run_tasks(N * H, nt, [&](int64_t task) {
      const int64_t n = task / H, h = task % H;
      if (ip[n] < 0) return;
      for (int64_t t = cp[n]; t < cp[n + 1]; ++t) {
        float* p = normalized_data + (t * H + h) * (3 * D);
        ::kda_caller_math_20261110::norm_row(p, p + D, p + 2 * D,
                   qp + t * qs + h * qh, kp + t * ks + h * kh,
                   gp + (t * H + h) * D);
      }
    });
  }

  run_tasks(N * H * R, nt, [&](int64_t task) {
    const int64_t n = task / (H * R);
    const int64_t h = (task / R) % H;
    const int64_t v0 = (task % R) * rows;
    if (ip[n] < 0) return;
    float* state = sp + (int64_t(ip[n]) * H + h) * D * D;
    alignas(64) float local_q[D], local_k[D], local_e[D];
    for (int64_t t = cp[n]; t < cp[n + 1]; ++t) {
      const float *qn, *kn, *eg;
      if (style == 1) {
        const float* p = normalized_data + (t * H + h) * (3 * D);
        qn = p; kn = p + D; eg = p + 2 * D;
      } else {
        ::kda_caller_math_20261110::norm_row(local_q, local_k, local_e,
                   qp + t * qs + h * qh, kp + t * ks + h * kh,
                   gp + (t * H + h) * D);
        qn = local_q; kn = local_k; eg = local_e;
      }
      float kq = 0.f;
      if (style == 2) {
        __m512 dot = _mm512_setzero_ps();
        for (int b = 0; b < 8; ++b) {
          dot = _mm512_fmadd_ps(_mm512_loadu_ps(kn + b * 16),
                                _mm512_loadu_ps(qn + b * 16), dot);
        }
        kq = _mm512_reduce_add_ps(dot);
      }
      for (int64_t value = v0; value < v0 + rows; ++value) {
        __m512 live[8];
        __m512 pred = _mm512_setzero_ps();
        __m512 old_readout = _mm512_setzero_ps();
        for (int b = 0; b < 8; ++b) {
          live[b] = _mm512_mul_ps(
              _mm512_loadu_ps(state + value * D + b * 16),
              _mm512_loadu_ps(eg + b * 16));
          pred = _mm512_fmadd_ps(live[b], _mm512_loadu_ps(kn + b * 16), pred);
          if (style == 2) {
            old_readout = _mm512_fmadd_ps(
                live[b], _mm512_loadu_ps(qn + b * 16), old_readout);
          }
        }
        const float delta =
            (float(vp[t * vs + h * vh + value]) - _mm512_reduce_add_ps(pred)) *
            bp[t * H + h];
        __m512 readout = _mm512_setzero_ps();
        for (int b = 0; b < 8; ++b) {
          live[b] = _mm512_fmadd_ps(_mm512_loadu_ps(kn + b * 16),
                                   _mm512_set1_ps(delta), live[b]);
          _mm512_storeu_ps(state + value * D + b * 16, live[b]);
          if (style != 2) {
            readout = _mm512_fmadd_ps(
                live[b], _mm512_loadu_ps(qn + b * 16), readout);
          }
        }
        const float out = style == 2
            ? _mm512_reduce_add_ps(old_readout) + delta * kq
            : _mm512_reduce_add_ps(readout);
        op[(t * H + h) * D + value] = BF(out);
      }
    }
  });
  return {output, states};
}
} // namespace kda_caller_decode_20261110

namespace kda_caller_ops_20261110 {
using Result = std::tuple<at::Tensor, at::Tensor>;
struct ExecutorScope {
  int old;
  explicit ExecutorScope(int kind): old(kda_caller_decode_20261110::executor_kind) {
    TORCH_CHECK(!kda_caller_math_20261110::executor_worker_context() &&
                !kda_caller_math_20261110::executor_caller_dispatching(),
                "recursive isolated KDA executor dispatch is unsupported");
    TORCH_CHECK(kind == 1 || kind == 2, "executor kind1=clone-all,2=caller");
    kda_caller_decode_20261110::executor_kind = kind;
  }
  ~ExecutorScope() { kda_caller_decode_20261110::executor_kind = old; }
};
Result decode(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
              const at::Tensor& g, const at::Tensor& beta, const at::Tensor& states,
              const at::Tensor& indices, const at::Tensor& cu,
              int64_t workers, int64_t kind) {
  TORCH_CHECK(workers == 8 || workers == 16, "isolated scope is logical W8/W16");
  ExecutorScope scope(static_cast<int>(kind));
  return kda_caller_decode_20261110::decode(q,k,v,g,beta,states,indices,cu,128,workers,0);
}
at::Tensor mapping(int64_t workers, int64_t kind) {
  TORCH_CHECK(workers == 8 || workers == 16, "isolated scope W8/W16");
  TORCH_CHECK(kind == 1 || kind == 2, "executor kind1/2");
  return kind == 1 ? kda_caller_all_20261110::mapping(workers) : kda_caller_part_20261110::mapping(workers);
}
int64_t setup_ns(int64_t workers, int64_t kind) {
  TORCH_CHECK(workers == 8 || workers == 16, "isolated scope W8/W16");
  TORCH_CHECK(kind == 1 || kind == 2, "executor kind1/2");
  return kind == 1 ? kda_caller_all_20261110::setup_ns(workers) : kda_caller_part_20261110::setup_ns(workers);
}
at::Tensor metadata() {
  cpu_set_t affinity;
  CPU_ZERO(&affinity);
  TORCH_CHECK(pthread_getaffinity_np(pthread_self(),sizeof(affinity),&affinity)==0,
              "caller affinity read");
  auto result=at::empty({5},at::TensorOptions().dtype(at::kLong));
  auto* p=result.data_ptr<int64_t>();
  p[0]=syscall(SYS_gettid); p[1]=sched_getcpu(); p[2]=CPU_COUNT(&affinity);
  p[3]=_mm_getcsr(); p[4]=omp_get_max_threads();
  return result;
}
struct ProbeLife { std::atomic<int64_t> active{0}, completed{0}; };
struct ActiveScope {
  ProbeLife& life;
  explicit ActiveScope(ProbeLife& value):life(value){life.active.fetch_add(1);}
  ~ActiveScope(){life.active.fetch_sub(1);}
};
at::Tensor exception_lifetime(int64_t workers, int64_t kind, int64_t throw_task) {
  TORCH_CHECK(workers==8||workers==16,"isolated scope W8/W16");
  TORCH_CHECK(kind==1||kind==2,"executor kind1/2");
  constexpr int64_t tasks=64;
  TORCH_CHECK(throw_task>=0&&throw_task<tasks,"throw task within64");
  auto life=std::make_shared<ProbeLife>();
  std::weak_ptr<ProbeLife> weak=life;
  std::function<void(int64_t)> callback=[life,throw_task](int64_t task) {
    ActiveScope active(*life);
    if(task==throw_task) throw std::runtime_error("injected isolated pool task failure");
    life->completed.fetch_add(1,std::memory_order_relaxed);
  };
  bool caught=false;
  try {
    if(kind==1) kda_caller_all_20261110::run_tasks(workers,tasks,callback);
    else kda_caller_part_20261110::run_tasks(workers,tasks,callback);
  } catch(const std::exception&) {caught=true;}
  const int64_t active=life->active.load(),completed=life->completed.load();
  callback={};life.reset();
  const bool expired=weak.expired();
  std::vector<int64_t> recovered(tasks,0);
  auto recovery=[&](int64_t task){recovered[task]=1;};
  if(kind==1) kda_caller_all_20261110::run_tasks(workers,tasks,recovery);
  else kda_caller_part_20261110::run_tasks(workers,tasks,recovery);
  auto result=at::empty({5},at::TensorOptions().dtype(at::kLong));
  auto* p=result.data_ptr<int64_t>();
  p[0]=caught;p[1]=active;p[2]=expired;p[3]=completed;
  p[4]=std::accumulate(recovered.begin(),recovered.end(),int64_t(0));
  TORCH_CHECK(caught&&active==0&&expired&&p[4]==tasks,
              "executor exception/lifetime/recovery check failed");
  return result;
}
} // namespace kda_caller_ops_20261110

TORCH_LIBRARY(kda_caller_probe_20261110,m) {
  m.def("decode(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int workers, int kind) -> (Tensor, Tensor(a!))");
  m.def("mapping(int workers, int kind) -> Tensor",kda_caller_ops_20261110::mapping);
  m.def("setup_ns(int workers, int kind) -> int",kda_caller_ops_20261110::setup_ns);
  m.def("metadata() -> Tensor",kda_caller_ops_20261110::metadata);
  m.def("exception_lifetime(int workers, int kind, int throw_task) -> Tensor",kda_caller_ops_20261110::exception_lifetime);
}
TORCH_LIBRARY_IMPL(kda_caller_probe_20261110,CPU,m) {
  m.impl("decode",kda_caller_ops_20261110::decode);
}
