"""Source-copy timing instrumentation and dispatch-only probes."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/causal_diagnosis_20261109';O.mkdir(parents=True,exist_ok=True)
s=(R/'research/kda_system/kda_optimality.cpp').read_text();s=s[:s.index('TORCH_LIBRARY(kda_optimality')]
s=s.replace('namespace kda_optimality','namespace diagnosis_core')
extra=r'''
#include <chrono>
#include <memory>
#include <sched.h>
using DiagnosticResult=std::tuple<at::Tensor,at::Tensor,at::Tensor>;
inline double diagnostic_ns(){return double(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());}
struct ClockPhases {
 bool on;double *row,last;int phase;
 ClockPhases(bool enabled,double* r):on(enabled),row(r),last(enabled?diagnostic_ns():0),phase(2){}
 void next(int p){if(on){double now=diagnostic_ns();row[phase]+=now-last;last=now;}phase=p;}
};
'''
s=s.replace('using BF=at::BFloat16;',extra+'\nnamespace causal_diagnosis {\nusing BF=at::BFloat16;',1)
a=s.index('Result run(');b=s.index('at::Tensor reference_update(',a);body=s[a:b]
body=body.replace('Result run(','DiagnosticResult run(').replace('int64_t tune){','int64_t tune,bool profile){')
body=body.replace(' auto output=at::zeros', ''' auto stats=at::zeros({N*H+1,16},q.options().dtype(at::kDouble));auto dp=stats.data_ptr<double>();
 double begin=profile?diagnostic_ns():0;
 auto output=at::zeros''')
body=body.replace(' at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){', ''' if(profile)dp[1]=diagnostic_ns()-begin;
 double parallel_start=profile?diagnostic_ns():0;
 at::parallel_for(0,N*H,0,[&](int64_t lo,int64_t hi){
  double *dr=dp+(lo+1)*16;double entry=profile?diagnostic_ns():0;
  if(profile){dr[12]=lo;dr[13]=hi;dr[14]=sched_getcpu();dr[15]=1;}
  ClockPhases ph(profile,dr);''')
body=body.replace('ScopedFTZ denormal_scope; Scratch z(chunk);','ScopedFTZ denormal_scope; Scratch z(chunk);ph.next(3);')
body=body.replace('   if(selected==2){','   if(selected==2){ph.next(8);')
body=body.replace('    continue;\n   }\n   if(selected!=8)', '    ph.next(3);continue;\n   }\n   if(selected!=8)',1)
body=body.replace('     int m=std::min(C,cp[n+1]-start);','     ph.next(3);int m=std::min(C,cp[n+1]-start);')
body=body.replace('     // Incoming-state rows','     ph.next(4);\n     // Incoming-state rows')
body=body.replace('     // Bounded safe-gate','     ph.next(5);\n     // Bounded safe-gate')
body=body.replace('     // L delta','     ph.next(6);\n     // L delta')
body=body.replace('     if(canonical){\n      // Fused reverse','     ph.next(7);\n     if(canonical){\n      // Fused reverse')
body=body.replace('    at::native::cpublas::brgemm_release();','    ph.next(9);at::native::cpublas::brgemm_release();ph.next(3);')
body=body.replace(' });\n return {output,final};','''  ph.next(10);if(profile)dr[0]=diagnostic_ns()-entry;
 });
 if(profile){dp[0]=diagnostic_ns()-begin;dp[2]=diagnostic_ns()-parallel_start;}
 return {output,final,stats};''')
assert 'return {output,final,stats}' in body and 'ph.next(7)' in body
s=s[:a]+body+s[b:]
tail=r'''
}
namespace causal_diagnosis {
at::Tensor overhead(int64_t tasks,int64_t grain,int64_t scratch,bool profile){
 TORCH_CHECK(tasks>=1&&tasks<=1024&&grain>=0&&scratch>=0&&scratch<=3,"overhead controls");
 auto stats=at::zeros({tasks+1,16},at::TensorOptions().dtype(at::kDouble));double* dp=stats.data_ptr<double>();double begin=profile?diagnostic_ns():0;
 at::parallel_for(0,tasks,grain,[&](int64_t lo,int64_t hi){double start=profile?diagnostic_ns():0;double* row=dp+(lo+1)*16;
  double allocated=0;
  {std::unique_ptr<Scratch> z;std::vector<float> lean;thread_local std::unique_ptr<Scratch> cached;
   if(scratch==1)z=std::make_unique<Scratch>(32);
   if(scratch==2)lean.resize(3*D);
   if(scratch==3&&!cached)cached=std::make_unique<Scratch>(32);
   if(profile)allocated=diagnostic_ns();
   volatile float sum=0;for(int j=lo;j<hi;++j)sum=sum+float(j);
   if(z)sum=sum+z->s[0];if(!lean.empty())sum=sum+lean[0];if(scratch==3)sum=sum+cached->s[0];
  }
  if(profile){row[0]=diagnostic_ns()-start;row[2]=allocated-start;row[12]=lo;row[13]=hi;row[14]=sched_getcpu();row[15]=1;}
 });if(profile)dp[0]=diagnostic_ns()-begin;return stats;
}
TORCH_LIBRARY(causal_diagnosis,m){
 m.def("forward(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor idx, Tensor cu, int chunk, int mode, int tune, bool profile) -> (Tensor, Tensor(a!), Tensor)");
 m.def("overhead(int tasks, int grain, int scratch, bool profile) -> Tensor");
}
TORCH_LIBRARY_IMPL(causal_diagnosis,CPU,m){m.impl("forward",diagnosis_core::run);m.impl("overhead",overhead);}
}
'''
source=R/'research/kda_system/causal_diagnosis.cpp';source.write_text(s+tail)
os.environ['MAX_JOBS']='1'
from torch.utils.cpp_extension import load
build=R/'.cache/torch_extensions/causal_diagnosis';build.mkdir(parents=True,exist_ok=True)
load(name='causal_diagnosis',sources=[str(source)],build_directory=str(build),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
paths=[Path(__file__),source,build/'causal_diagnosis.so']
(O/'build.json').write_text(json.dumps(dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},phase_columns=['callback_total','reserved','scratch_setup','normalize_and_zero','incoming_producer_pack_gemm','coefficients','solve_output_pack_gemm','outgoing_producer_pack_gemm','short_recurrence','tile_release','epilogue','unused','task_lo','task_hi','cpu','active'],scope='Source-copy exact core with phase clocks only when enabled; source flags0/1/2/4/7. Extra diagnostic stats allocation is common to all flags. Dispatch-only control has no valid KDA output and cannot be reported as operator performance.'),indent=2)+'\n')
print('CAUSAL DIAG BUILT',flush=True)
