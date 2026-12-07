"""Detached C/W diagnostic, generated from frozen corrected production include. Docker only."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");NAME="kda_state_io_cw_20261202";BUILD=ROOT/".cache/torch_extensions"/NAME
BUILD.mkdir(parents=True,exist_ok=True)
BASE=ROOT/".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.cpp"
INCLUDE=ROOT/"research/kda_system/cooperative_head_20261130/cooperative_head.inc"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(INCLUDE)=="82b3c21d188f8098de206be3858afee83c4a69e5d5a1126c8720940a45c10372"
prefix=BASE.read_text().split("// Experimental C32 intra-head cooperative prefill.")[0]
def one(s,old,new):
 assert s.count(old)==1,(old,s.count(old))
 return s.replace(old,new)
original=INCLUDE.read_text()
body=original
extra=r"""
struct ConsumeStats {
  double phase[2][9]{};
  int64_t count[2]{};
};
// Conditioning is outside the per-phase timers, and changes no tensor values.
// clflush is an artificial memory-cold intervention, not production behavior.
inline void condition_state(float* state,int RV,int mode) {
  if(mode==1) {
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)_mm_clflush(state+x);
    _mm_mfence();
  } else if(mode==2) {
    __m512 sum=_mm512_setzero_ps();
    for(int64_t x=0;x<int64_t(RV)*D;x+=16)
      sum=_mm512_add_ps(sum,_mm512_loadu_ps(state+x));
    volatile float sink=_mm512_reduce_add_ps(sum);(void)sink;
    asm volatile("" : : "r"(state) : "memory");
  }
}
"""
body=one(body,"inline void consume(",extra+"\ninline void consume(")
body=one(body,"int64_t vs,int64_t vh) {","int64_t vs,int64_t vh,ConsumeStats* observe,int bucket,int cache_mode) {\n  condition_state(state,RV,cache_mode);\n  double last=observe?kda_cache_vecnorm_prefill::flow_stamp():0;\n  auto mark=[&](int p) { if(observe) { const double now=kda_cache_vecnorm_prefill::flow_stamp(); observe->phase[bucket][p]+=now-last;last=now; } };\n  if(observe)++observe->count[bucket];")
body=one(body,"kda_cache_vecnorm_prefill::pack_state_rows(z.state_b.data(),state,RV);","kda_cache_vecnorm_prefill::pack_state_rows(z.state_b.data(),state,RV);\n  mark(0);")
body=one(body,"p.rb,z.state_b.data(),z.inter.data());","p.rb,z.state_b.data(),z.inter.data());\n  mark(1);")
body=one(body,"std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);","std::fill(z.delta.begin()+int64_t(m)*RV,z.delta.end(),0.f);\n  mark(2);")
body=one(body,"pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);","pack_b(z.delta_b.data(),z.delta.data(),C,RV,RV);\n  mark(3);")
body=one(body,"p.coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);","p.coeff,z.delta_b.data(),z.inter.data()+int64_t(m)*RV);\n  mark(4);")
body=one(body,"blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);","mark(5);\n  blocked_delta(z.delta_t.data(),z.delta.data(),m,RV,C,RV);\n  mark(6);")
body=one(body,"at::native::cpublas::brgemm(RV,D,C,C,D,D,true,z.delta_t.data(),p.wb,state);","mark(7);\n  at::native::cpublas::brgemm(RV,D,C,C,D,D,true,z.delta_t.data(),p.wb,state);\n  mark(8);")
body=one(body,"bool profile) {","bool profile,int64_t cache_mode) {")
body=one(body,"at::zeros({P,9},","at::zeros({P,29},")
body=one(body,"double prep_ns=0,consume_ns=0,wait_ns=0;","double prep_ns=0,consume_ns=0,wait_ns=0;\n    ConsumeStats consume_stats;")
body=one(body,"consume(*private_prep,rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh);","consume(*private_prep,rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,0,int(cache_mode));")
body=one(body,"consume(private_window[c],rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh);","consume(private_window[c],rows,op,state,vp,bet,start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));")
# Two shared-prep callsites have the same continuation.
assert body.count("start,m,h,rank*RV,RV,H,vs,vh);")==2
body=body.replace("start,m,h,rank*RV,RV,H,vs,vh);","start,m,h,rank*RV,RV,H,vs,vh,profile?&consume_stats:nullptr,c==0?0:1,int(cache_mode));")
body=one(body,"metrics.data_ptr<double>()+tid*9","metrics.data_ptr<double>()+tid*29")
body=one(body,"row[8]=CPU_COUNT(&affinity);","row[8]=CPU_COUNT(&affinity);\n      for(int b=0;b<2;++b) { row[9+b*10]=consume_stats.count[b];\n        for(int p=0;p<9;++p)row[10+b*10+p]=consume_stats.phase[b][p]*1e-6; }")
assert body.count("bool reuse_workspace) {")==2
body=body.replace("bool reuse_workspace) {","bool reuse_workspace,int64_t cache_mode) {")
body=one(body,"prep_mode,output_mode,reuse_workspace,false);","prep_mode,output_mode,reuse_workspace,false,cache_mode);")
body=one(body,"prep_mode,output_mode,reuse_workspace,true);","prep_mode,output_mode,reuse_workspace,true,cache_mode);")
assert body.count("bool reuse_workspace) ->")==2
body=body.replace("bool reuse_workspace) ->","bool reuse_workspace, int cache_mode) ->")
body=one(body,"output_mode>=0&&output_mode<=2,","output_mode>=0&&output_mode<=2&&cache_mode>=0&&cache_mode<=2,")
sources=[]
for C in [16,32,64,128]:
 name="kda_cw"+str(C)
 code=body.replace("kda_cache_team",name).replace("constexpr int C=32;","constexpr int C="+str(C)+";")
 code+=f"""
namespace {name} {{
int64_t growth() {{ return scratch_growths.load(std::memory_order_relaxed); }}
int64_t prepared_bytes() {{ return sizeof(Prepared); }}
}}
TORCH_LIBRARY_FRAGMENT({name},m) {{
 m.def("growth() -> int");m.impl("growth",{name}::growth);
 m.def("prepared_bytes() -> int");m.impl("prepared_bytes",{name}::prepared_bytes);
}}
"""
 sources.append(code)
ref=r"""
namespace kda_state_io_reference {
using Result=std::tuple<at::Tensor,at::Tensor>;
Result prefill(const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
 const at::Tensor& g,const at::Tensor& beta,const at::Tensor& state,
 const at::Tensor& idx,const at::Tensor& cu,int64_t C) {
 return kda_cache_vecnorm_prefill::window_prefill(q,k,v,g,beta,state,idx,cu,C,1,64);
}
}
TORCH_LIBRARY(kda_state_io_reference,m) {
m.def("prefill(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor(a!) state, Tensor idx, Tensor cu, int C) -> (Tensor, Tensor(a!))");
m.impl("prefill",torch::dispatch(c10::DispatchKey::CPU,TORCH_FN(kda_state_io_reference::prefill)));
}
"""
source=BUILD/(NAME+".cpp");source.write_text(prefix+"\n".join(sources)+ref)
helper=BASE.parent/"cache_helpers.inc";(BUILD/"cache_helpers.inc").write_bytes(helper.read_bytes())
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-DAMX_KDA_SCRATCH_AUDIT","-fopenmp"]
binary=load(name=NAME,sources=[str(source)],build_directory=str(BUILD),
 extra_include_paths=[str(BUILD)],extra_cflags=flags,extra_ldflags=["-fopenmp"],
 is_python_module=False,verbose=True)
receipt={"base_sha256":sha(BASE),"include_sha256":sha(INCLUDE),"source_sha256":sha(source),
 "helper_sha256":sha(helper),"binary_sha256":sha(binary),"builder_sha256":sha(__file__),"flags":flags,
 "scope":"detached generated C16/32/64/128 private windows; no production routing change; phase timers and state cache controls"}
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("CW_BUILT",json.dumps(receipt),flush=True)
