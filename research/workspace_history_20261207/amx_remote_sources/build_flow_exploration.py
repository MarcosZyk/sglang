"""Isolated flow v2 with explicit output-touch and prepared-workspace controls."""
from pathlib import Path
import datetime,hashlib,json,os
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/flow_exploration_20261110'
src=R/'research/kda_system/kda_next.cpp';text=src.read_text();text=text[:text.index('TORCH_LIBRARY(kda_next,')]
text=text.replace('namespace kda_next','namespace kda_flow_reference').replace('kda_next::','kda_flow_reference::')
helper=r'''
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
'''
anchor='using Result=std::tuple<at::Tensor,at::Tensor>;';assert text.count(anchor)==1;text=text.replace(anchor,helper+'\n'+anchor)
old='auto output=at::zeros({T,H,D},q.options());';assert text.count(old)==1;text=text.replace(old,'auto output=flow_empty_output(q,indices,cu);')
text='#include <omp.h>\n#include <sched.h>\n'+text
text += '\n'+(R/'research/kda_system/kda_flow_pool.inc').read_text()+'\n'+(R/'research/kda_system/kda_flow_decode.inc').read_text()+'\n'+(R/'research/kda_system/kda_flow_prefill.inc').read_text()+'\n'+(R/'research/kda_system/kda_flow_balanced.inc').read_text()
text += r'''
namespace kda_flow_controls {
using Result=std::tuple<at::Tensor,at::Tensor>;
Result reference_output(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,const at::Tensor&cu,int64_t chunk,int64_t mode,int64_t tune,int64_t output_mode){
 TORCH_CHECK(output_mode>=0&&output_mode<=2,"output mode");
 kda_flow_reference::OutputScope scope(output_mode);
 return kda_flow_reference::run(q,k,v,g,beta,states,indices,cu,chunk,mode,tune);
}
struct PoolScope {bool old;PoolScope():old(kda_flow_decode::dedicated_executor){kda_flow_decode::dedicated_executor=true;}~PoolScope(){kda_flow_decode::dedicated_executor=old;}};
Result decode_pool(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,const at::Tensor&cu,int64_t rows,int64_t workers,int64_t style){
 PoolScope scope;return kda_flow_decode::decode(q,k,v,g,beta,states,indices,cu,rows,workers,style);
}
std::tuple<at::Tensor,at::Tensor,at::Tensor> prefill_profile(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,const at::Tensor&cu,int64_t chunk,int64_t window,int64_t rows,bool raw){
 kda_flow_prefill::profile_rows.clear();kda_flow_prefill::profile_enabled=true;kda_flow_prefill::raw_prepared=raw;
 double begin=kda_flow_prefill::flow_stamp();Result result;
 try{result=kda_flow_prefill::window_prefill(q,k,v,g,beta,states,indices,cu,chunk,window,rows);}
 catch(...){kda_flow_prefill::profile_enabled=false;kda_flow_prefill::raw_prepared=false;throw;}
 double wall=kda_flow_prefill::flow_stamp()-begin;kda_flow_prefill::profile_enabled=false;kda_flow_prefill::raw_prepared=false;
 auto metrics=at::zeros({int64_t(kda_flow_prefill::profile_rows.size()+1),5},q.options().dtype(at::kDouble));double* p=metrics.data_ptr<double>();p[0]=wall;
 for(size_t i=0;i<kda_flow_prefill::profile_rows.size();++i)for(int j=0;j<5;++j)p[(i+1)*5+j]=kda_flow_prefill::profile_rows[i][j];
 return {std::get<0>(result),std::get<1>(result),metrics};
}
struct PrepScope{bool old;PrepScope():old(kda_flow_prefill::raw_prepared){kda_flow_prefill::raw_prepared=true;}~PrepScope(){kda_flow_prefill::raw_prepared=old;}};
Result prefill_raw(const at::Tensor&q,const at::Tensor&k,const at::Tensor&v,const at::Tensor&g,const at::Tensor&beta,const at::Tensor&states,const at::Tensor&indices,const at::Tensor&cu,int64_t chunk,int64_t window,int64_t rows){
 PrepScope scope;return kda_flow_prefill::window_prefill(q,k,v,g,beta,states,indices,cu,chunk,window,rows);
}
at::Tensor mapping(int64_t workers){
 TORCH_CHECK(workers>=1&&workers<=96,"worker mapping");
 auto result=at::zeros({workers,8},at::TensorOptions().dtype(at::kLong));auto p=result.data_ptr<int64_t>();
 kda_flow_decode::run_tasks(workers,workers,[&](int64_t j){cpu_set_t mask;CPU_ZERO(&mask);sched_getaffinity(0,sizeof(mask),&mask);p[j*8]=sched_getcpu();p[j*8+1]=CPU_COUNT(&mask);p[j*8+2]=omp_get_num_threads();});
 return result;
}
}
TORCH_LIBRARY(kda_flow,m){
 m.def("reference(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode, int tune) -> (Tensor, Tensor(a!))");
 m.def("reference_output(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode, int tune, int output_mode) -> (Tensor, Tensor(a!))");
 m.def("decode(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int rows, int workers, int style) -> (Tensor, Tensor(a!))");
 m.def("prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int window, int rows) -> (Tensor, Tensor(a!))");
 m.def("prefill_raw(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int window, int rows) -> (Tensor, Tensor(a!))");
 m.def("decode_pool(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int rows, int workers, int style) -> (Tensor, Tensor(a!))");
 m.def("balanced(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int mode, int tune) -> (Tensor, Tensor(a!))");
 m.def("prefill_profile(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) states, Tensor indices, Tensor cu, int chunk, int window, int rows, bool raw) -> (Tensor, Tensor(a!), Tensor)");
 m.def("mapping_pool(int workers) -> Tensor",[](int64_t p){return kda_flow_pool::mapping(int(p));});
 m.def("pool_setup_ns(int workers) -> int",[](int64_t p){return kda_flow_pool::setup_ns(int(p));});
 m.def("mapping(int workers) -> Tensor",kda_flow_controls::mapping);
}
TORCH_LIBRARY_IMPL(kda_flow,CPU,m){
 m.impl("reference",kda_flow_reference::run);
 m.impl("reference_output",kda_flow_controls::reference_output);
 m.impl("decode",kda_flow_decode::decode);
 m.impl("prefill",kda_flow_prefill::window_prefill);
 m.impl("prefill_raw",kda_flow_controls::prefill_raw);
 m.impl("decode_pool",kda_flow_controls::decode_pool);
 m.impl("balanced",kda_flow_balanced::run);
 m.impl("prefill_profile",kda_flow_controls::prefill_profile);
}
'''
p=R/'research/kda_system/kda_flow.cpp';p.write_text(text);os.environ['MAX_JOBS']='1'
from torch.utils.cpp_extension import load
b=R/'.cache/torch_extensions/kda_flow';b.mkdir(exist_ok=True)
load(name='kda_flow',sources=[str(p)],build_directory=str(b),extra_cflags=['-O3','-std=c++20','-march=native','-DCPU_CAPABILITY_AVX512','-fopenmp'],extra_ldflags=['-fopenmp'],is_python_module=False,verbose=True)
paths=[src,p,Path(__file__),R/'research/kda_system/kda_flow_prefill.inc',R/'research/kda_system/kda_flow_decode.inc',R/'research/kda_system/kda_flow_pool.inc',R/'research/kda_system/kda_flow_balanced.inc',b/'kda_flow.so']
(O/'flow_build_v3.json').write_text(json.dumps(dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},common_repairs=['focused scratch/live-padding from next tune31','fresh output, default pre-touched/zeroed consistently across all arms'],scope='Isolated v2, output zero/empty/page-prefault single-factor controls, prepared-workspace no-init control, explicit team mapping. Pilot v1 source/binary preserved.'),indent=2)+'\n')
print('FLOW V3 LIBRARY BUILT',flush=True)
