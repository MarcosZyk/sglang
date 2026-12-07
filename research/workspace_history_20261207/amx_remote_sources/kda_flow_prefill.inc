// Bounded-window, shared-preparation KDA prefill candidate.
// Include after the original global BF/D/norm_row/transpose16/store_pair/
// pack_b/blocked_delta/paired_weight helpers. No original source is changed.
// All arithmetic follows canonical mode8: BF16 GEMM operands, FP32 state,
// activated log-gate inputs, FP32 direct triangular substitution.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <tuple>
#include <vector>

namespace kda_flow_prefill {
thread_local bool raw_prepared=false;
thread_local bool profile_enabled=false;
thread_local std::vector<std::array<double,5>> profile_rows;
inline double flow_stamp(){return double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());}
template<class T> struct PrepBuffer {
 std::vector<T> cleared;std::unique_ptr<T[]> raw;
 PrepBuffer(int64_t n,bool noinit){if(noinit)raw.reset(new T[n]);else cleared.resize(n);}
 T* data(){return raw?raw.get():cleared.data();}
};
using Result = std::tuple<at::Tensor, at::Tensor>;

struct PrepJob {
  int64_t sequence, head, local_chunk, start;
  int m;
};
struct RowJob {
  int64_t sequence, head;
  int value_start;
};
struct PrepWork {
  std::vector<float> q, k, alpha, coeff;
  explicit PrepWork(int C)
      : q(int64_t(C)*D), k(int64_t(C)*D), alpha(int64_t(C)*D),
        coeff(int64_t(C)*C) {}
};
struct RowWork {
  std::vector<BF> state_b, delta_b, delta_t;
  std::vector<float> inter, delta;
  RowWork(int C, int RV)
      : state_b(int64_t(D)*RV), delta_b(int64_t(C)*RV),
        delta_t(int64_t(RV)*C), inter(int64_t(2)*C*RV),
        delta(int64_t(C)*RV) {}
};

// Convert a canonical contiguous [RV,K] state slice into packed S^T[K,RV].
// Every row of the source is loaded contiguously; no gather/full FP32 copy.
inline void pack_state_rows(BF* dst, const float* state, int RV) {
  for (int v=0; v<RV; v+=16) {
    for (int k=0; k<D; k+=16) {
      __m512 x[16], y[16];
      for (int a=0; a<16; ++a)
        x[a] = _mm512_loadu_ps(state + int64_t(v+a)*D+k);
      transpose16(x,y);
      for (int a=0; a<16; a+=2)
        store_pair(dst + int64_t(k+a)*RV + 2*v, y[a], y[a+1]);
    }
  }
}

Result window_prefill(const at::Tensor& q, const at::Tensor& k,
                      const at::Tensor& v, const at::Tensor& g,
                      const at::Tensor& beta, const at::Tensor& states,
                      const at::Tensor& indices, const at::Tensor& cu,
                      int64_t chunk, int64_t window, int64_t value_rows) {
  TORCH_CHECK(q.device().is_cpu() && k.device().is_cpu() &&
              v.device().is_cpu() && g.device().is_cpu() &&
              beta.device().is_cpu() && states.device().is_cpu() &&
              indices.device().is_cpu() && cu.device().is_cpu(),
              "All KDA window-prefill tensors must be CPU tensors");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16 && q.dim()==3 &&
              q.size(2)==D && q.stride(2)==1,
              "q: BF16 [T,H,128], contiguous channel dimension");
  TORCH_CHECK(k.sizes()==q.sizes() && v.sizes()==q.sizes() &&
              k.scalar_type()==at::kBFloat16 &&
              v.scalar_type()==at::kBFloat16 &&
              k.stride(2)==1 && v.stride(2)==1,
              "k/v shapes, dtypes and channel strides must match q");
  TORCH_CHECK(g.sizes()==q.sizes() && g.scalar_type()==at::kFloat &&
              g.is_contiguous(), "g: activated FP32 log gates [T,H,128]");
  const int64_t T=q.size(0), H=q.size(1), N=indices.numel();
  TORCH_CHECK(beta.dim()==2 && beta.size(0)==T && beta.size(1)==H &&
              beta.scalar_type()==at::kFloat && beta.is_contiguous(),
              "beta: activated FP32 [T,H]");
  TORCH_CHECK(states.dim()==4 && states.size(1)==H &&
              states.size(2)==D && states.size(3)==D &&
              states.scalar_type()==at::kFloat && states.is_contiguous(),
              "states: canonical FP32 [slot,H,V,K]");
  TORCH_CHECK(indices.dim()==1 && cu.dim()==1 &&
              indices.scalar_type()==at::kInt && cu.scalar_type()==at::kInt &&
              indices.is_contiguous() && cu.is_contiguous() && cu.numel()==N+1,
              "indices/cu: contiguous int32 vectors, cu has N+1 elements");
  TORCH_CHECK(chunk==16 || chunk==32 || chunk==64 || chunk==128,
              "chunk must be 16,32,64 or 128");
  TORCH_CHECK(window>0, "window must be positive");
  TORCH_CHECK(value_rows==16 || value_rows==32 ||
              value_rows==64 || value_rows==128,
              "value_rows must be 16,32,64 or 128");
  const int C=int(chunk), RV=int(value_rows);
  const auto* ip=indices.data_ptr<int32_t>();
  const auto* cp=cu.data_ptr<int32_t>();
  TORCH_CHECK(cp[0]==0 && cp[N]==T, "cu must cover the packed input");
  std::vector<int64_t> nchunks(N), count(N);
  int64_t maximum_chunks=0;
  for (int64_t n=0; n<N; ++n) {
    TORCH_CHECK(ip[n]>=-1 && ip[n]<states.size(0) && cp[n]<=cp[n+1],
                "valid independent state slots and nondecreasing cu required");
    for (int64_t j=0; j<n; ++j)
      TORCH_CHECK(ip[n]<0 || ip[n]!=ip[j], "state slots must be independent");
    const int64_t length=int64_t(cp[n+1])-cp[n];
    nchunks[n]=(length+C-1)/C;
    if (ip[n]>=0) maximum_chunks=std::max(maximum_chunks,nchunks[n]);
  }
  // Shared output policy: fresh ownership, only invalid-slot ranges require zeros.
  double setup_start=profile_enabled?flow_stamp():0;
  auto output=kda_flow_reference::flow_empty_output(q,indices,cu);
  if (maximum_chunks==0 || H==0) return {output,states};

  const int64_t W=std::min(window,maximum_chunks);
  const int64_t slots=N*H*W;
  const int64_t rb_stride=int64_t(2)*C*D;
  const int64_t coeff_stride=int64_t(C)*C;
  const int64_t w_stride=int64_t(C)*D;
  // Per prepared chunk/head: 6*C*D + 6*C*C + 4*D bytes.
  // These buffers are reused for every bounded window; none scales with total T.
  PrepBuffer<BF> all_rb(slots*rb_stride,raw_prepared), all_coeff(slots*coeff_stride,raw_prepared),
                  all_w(slots*w_stride,raw_prepared);
  PrepBuffer<float> all_a(slots*coeff_stride,raw_prepared), all_tail(slots*D,raw_prepared);
  std::vector<PrepJob> prep_jobs;
  std::vector<RowJob> row_jobs;
  prep_jobs.reserve(slots);
  row_jobs.reserve(N*H*(D/RV));

  const auto* qp=q.data_ptr<BF>();
  const auto* kp=k.data_ptr<BF>();
  const auto* vp=v.data_ptr<BF>();
  const auto* gp=g.data_ptr<float>();
  const auto* bet=beta.data_ptr<float>();
  auto* sp=states.data_ptr<float>();
  auto* op=output.data_ptr<BF>();
  const int64_t qs=q.stride(0), qh=q.stride(1);
  const int64_t ks=k.stride(0), kh=k.stride(1);
  const int64_t vs=v.stride(0), vh=v.stride(1);

  if(profile_enabled)profile_rows.push_back({-1,flow_stamp()-setup_start,0,0,double(slots*(6*C*D+6*C*C+4*D))});
  for (int64_t first_chunk=0; first_chunk<maximum_chunks; first_chunk+=W) {
    prep_jobs.clear(); row_jobs.clear();
    for (int64_t n=0; n<N; ++n) {
      count[n]=ip[n]<0 ? 0 : std::max<int64_t>(0,
          std::min(W,nchunks[n]-first_chunk));
      if (!count[n]) continue;
      for (int64_t h=0; h<H; ++h) {
        for (int64_t c=0; c<count[n]; ++c) {
          const int64_t start=int64_t(cp[n])+(first_chunk+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          prep_jobs.push_back({n,h,c,start,m});
        }
        for (int value=0; value<D; value+=RV)
          row_jobs.push_back({n,h,value});
      }
    }

    double prep_start=profile_enabled?flow_stamp():0;
    // Phase A: all independent chunk/head operand producers in this window.
    at::parallel_for(0,int64_t(prep_jobs.size()),0,
      [&](int64_t lo, int64_t hi) {
      ScopedFTZ denormal_scope;
      PrepWork z(C);
      for (int64_t task=lo; task<hi; ++task) {
        const auto& job=prep_jobs[task];
        const int64_t h=job.head, start=job.start;
        const int m=job.m;
        const int64_t slot=(job.sequence*H+h)*W+job.local_chunk;
        auto* rb=all_rb.data()+slot*rb_stride;
        auto* coeff=all_coeff.data()+slot*coeff_stride;
        auto* a=all_a.data()+slot*coeff_stride;
        auto* wb=all_w.data()+slot*w_stride;
        auto* tail=all_tail.data()+slot*D;
        for (int i=0; i<m; ++i)
          norm_row(z.q.data()+int64_t(i)*D, z.k.data()+int64_t(i)*D,
                   z.alpha.data()+int64_t(i)*D,
                   qp+(start+i)*qs+h*qh, kp+(start+i)*ks+h*kh,
                   gp+((start+i)*H+h)*D);

        alignas(64) float cumulative[D];
        std::fill(cumulative,cumulative+D,1.f);
        for (int i=0; i<m; ++i) {
          for (int d=0; d<D; d+=16) {
            const auto live=_mm512_mul_ps(_mm512_load_ps(cumulative+d),
                _mm512_loadu_ps(z.alpha.data()+int64_t(i)*D+d));
            _mm512_store_ps(cumulative+d,live);
            const auto kr=_mm512_mul_ps(
                _mm512_loadu_ps(z.k.data()+int64_t(i)*D+d),live);
            const auto qr=_mm512_mul_ps(
                _mm512_loadu_ps(z.q.data()+int64_t(i)*D+d),live);
            _mm256_storeu_si256((__m256i*)(rb+int64_t(i)*D+d),
                (__m256i)_mm512_cvtneps_pbh(kr));
            _mm256_storeu_si256((__m256i*)(rb+int64_t(m+i)*D+d),
                (__m256i)_mm512_cvtneps_pbh(qr));
          }
        }

        // Retain precisely the original SIMD reduction/decay order for F/L.
        std::fill(z.coeff.begin(),z.coeff.end(),0.f);
        for (int i=0; i<m; ++i) {
          alignas(64) float decay[D];
          std::fill(decay,decay+D,1.f);
          for (int j=i; j>=0; --j) {
            __m512 aq=_mm512_setzero_ps(), ak=_mm512_setzero_ps();
            for (int d=0; d<D; d+=16) {
              auto ev=_mm512_load_ps(decay+d);
              if (j<i) {
                ev=_mm512_mul_ps(ev,_mm512_loadu_ps(
                    z.alpha.data()+int64_t(j+1)*D+d));
                _mm512_store_ps(decay+d,ev);
              }
              const auto weighted=_mm512_mul_ps(ev,_mm512_loadu_ps(
                  z.k.data()+int64_t(j)*D+d));
              aq=_mm512_fmadd_ps(_mm512_loadu_ps(
                  z.q.data()+int64_t(i)*D+d),weighted,aq);
              ak=_mm512_fmadd_ps(_mm512_loadu_ps(
                  z.k.data()+int64_t(i)*D+d),weighted,ak);
            }
            z.coeff[int64_t(i)*C+j]=_mm512_reduce_add_ps(aq);
            if (j<i) a[int64_t(i)*C+j]=
                bet[(start+i)*H+h]*_mm512_reduce_add_ps(ak);
          }
        }
        for (int64_t p=0; p<coeff_stride; p+=16)
          _mm256_storeu_si256((__m256i*)(coeff+p),
              (__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(z.coeff.data()+p)));

        std::fill(tail,tail+D,1.f);
        // paired_weight requires an aligned tail because it uses load/store_ps.
        // all_tail is a std::vector, so pass an aligned local tail then copy it.
        alignas(64) float reverse_tail[D];
        std::fill(reverse_tail,reverse_tail+D,1.f);
        paired_weight(wb,z.k.data(),z.alpha.data(),m,D,reverse_tail);
        const int padded_pairs=((m+1)/2)*2;
        std::fill(wb+int64_t(padded_pairs)*D,wb+w_stride,BF(0));
        std::copy(reverse_tail,reverse_tail+D,tail);
      }
    });

    double prep_end=profile_enabled?flow_stamp():0;
    // Phase B: independent value rows, causal chunk progression within each row.
    at::parallel_for(0,int64_t(row_jobs.size()),0,
      [&](int64_t lo, int64_t hi) {
      ScopedFTZ denormal_scope;
      RowWork z(C,RV);
      for (int64_t task=lo; task<hi; ++task) {
        const auto& job=row_jobs[task];
        const int64_t n=job.sequence, h=job.head;
        const int value=job.value_start;
        float* state=sp+(int64_t(ip[n])*H+h)*D*D+int64_t(value)*D;
        for (int64_t c=0; c<count[n]; ++c) {
          const int64_t start=int64_t(cp[n])+(first_chunk+c)*C;
          const int m=int(std::min<int64_t>(C,int64_t(cp[n+1])-start));
          const int64_t slot=(n*H+h)*W+c;
          const auto* rb=all_rb.data()+slot*rb_stride;
          const auto* coeff=all_coeff.data()+slot*coeff_stride;
          const auto* a=all_a.data()+slot*coeff_stride;
          const auto* wb=all_w.data()+slot*w_stride;
          const auto* tail=all_tail.data()+slot*D;

          pack_state_rows(z.state_b.data(),state,RV);
          at::native::cpublas::brgemm(2*m,RV,D,D,RV,RV,false,
              rb,z.state_b.data(),z.inter.data());
          for (int i=0; i<m; ++i) {
            for (int d=0; d<RV; ++d)
              z.delta[int64_t(i)*RV+d]=bet[(start+i)*H+h]*
                  (float(vp[(start+i)*vs+h*vh+value+d])-
                   z.inter[int64_t(i)*RV+d]);
            for (int j=0; j<i; ++j) {
              for (int d=0; d<RV; d+=16) {
                const auto delta=_mm512_fnmadd_ps(
                    _mm512_set1_ps(a[int64_t(i)*C+j]),
                    _mm512_loadu_ps(z.delta.data()+int64_t(j)*RV+d),
                    _mm512_loadu_ps(z.delta.data()+int64_t(i)*RV+d));
                _mm512_storeu_ps(z.delta.data()+int64_t(i)*RV+d,delta);
              }
            }
          }
          // Readout uses K=C; the short tail must be initialized even if F is 0.
          std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);
          pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);
          at::native::cpublas::brgemm(m,RV,C,C,RV,RV,true,
              coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);
          for (int i=0; i<m; ++i)
            for (int d=0; d<RV; ++d)
              op[((start+i)*H+h)*D+value+d]=
                  BF(z.inter[int64_t(m+i)*RV+d]);

          blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);
          for (int r=0; r<RV; ++r) {
            for (int d=0; d<D; d+=16) {
              const auto decayed=_mm512_mul_ps(
                  _mm512_loadu_ps(state+int64_t(r)*D+d),
                  _mm512_loadu_ps(tail+d));
              _mm512_storeu_ps(state+int64_t(r)*D+d,decayed);
            }
          }
          at::native::cpublas::brgemm(RV,D,C,C,D,D,true,
              z.delta_t.data(),wb,state);
        }
      }
      at::native::cpublas::brgemm_release();
    });
    if(profile_enabled)profile_rows.push_back({double(first_chunk),prep_end-prep_start,flow_stamp()-prep_end,double(prep_jobs.size()),double(row_jobs.size())});
    // Both parallel_for calls complete before the shared buffers are reused.
  }
  return {output,states};
}
} // namespace kda_flow_prefill
