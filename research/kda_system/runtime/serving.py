"""Serving clocks and audits; all trace IO follows model timer."""
import contextvars,ctypes,functools,json,os,sys,time
from pathlib import Path
import torch
from .paths import PACKAGE,BUILD
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
CONTROL=Path(os.environ["AMX_HEAD_ABLATION_CONTROL"])
TRACE=Path(os.environ["AMX_HEAD_ABLATION_TRACE"]);MTRACE=Path(os.environ["AMX_PAPER_MODEL_TRACE"])
PREFILL_FLOW=os.environ.get("AMX_PREFILL_FLOW")=="1"
VARIANTS={"G":0,"S1":1,"S2":2,"S3":3,"S64":4,"Shared":5}
if PREFILL_FLOW:VARIANTS.update(G=7,N=8,A=9,V=10,L=11)
if os.environ.get("AMX_FLOAT_ENV_DIAGNOSTICS")=="1":VARIANTS.update(G0=7,G1=7,L0=11,L1=11,V0=10,V1=10)
PHASES=("prepare","short_conv","gate_beta","recurrence","gated_norm")
_MODEL=contextvars.ContextVar("clean_model",default=None)
_LAYER=contextvars.ContextVar("clean_layer",default=None)
WORKERS=None
def control():
 r=_MODEL.get()
 return r["control"] if r else json.loads(CONTROL.read_text())
def append(path,r):
 with path.open("a") as f:f.write(json.dumps(r,separators=(",",":"))+"\n")
def counts(owner=None):
 from . import pool as pool_runtime,decode as decode_route
 s=pool_runtime.POOL.stats()
 from . import decode_projection
 r={"head_growth":int(torch.ops.kda_head_reuse.scratch_growth_count()),
 "cw64_growth":int(torch.ops.kda_cw64.growth()),"team_growth":int(torch.ops.kda_budget_team.growth()),
 "graph_growth":int(torch.ops.kda_paper_balanced_20261207.growth()),"gpu_growth":int(torch.ops.kda_paper_gpu_v7.growth()),
 "gpu_initialized_bytes":int(torch.ops.kda_paper_gpu_v7.initialized_bytes()),"pool_misses":int(s["misses"]),
 **{"decode_"+k:int(v) for k,v in decode_route.COUNTERS.items()},
 **{"gate_projection_"+k:int(v) for k,v in decode_projection.COUNTERS.items()}}
 if PREFILL_FLOW:r["prefill_ablation_growth"]=int(torch.ops.kda_prefill_ablation.growth())
 if os.environ.get("AMX_LLAMA_PREFILL")=="1":r["llama_plan_growth"]=int(torch.ops.kda_llama_stack.growth())
 arena=getattr(owner,"_amx_moe_workspace",None)
 if arena:
  assert arena.ids.data_ptr()==arena.ids_ptr and arena.data.data_ptr()==arena.data_ptr
  r.update(moe_reserve=arena.reserve_count,moe_ids_ptr=arena.ids_ptr,moe_data_ptr=arena.data_ptr,
   moe_ids_bytes=arena.ids.numel()*4,moe_data_bytes=arena.data.numel())
 return r
def verify_workers():
 global WORKERS
 requested=list(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
 n=len(requested);lib=ctypes.CDLL(str(BUILD/"affinity_probe/probe.so"))
 a=(ctypes.c_int*n)();b=(ctypes.c_int*n)();lib.probe(a,b,ctypes.c_int(n))
 assert list(a)==requested and all(c==1 for c in b),(list(a),list(b),requested)
 assert torch.get_num_threads()==n
 assert int(os.environ["OMP_THREAD_LIMIT"]) in (n,2*n)
 assert int(os.environ.get("OMP_MAX_ACTIVE_LEVELS","1"))==1
 for k,v in {"OMP_NUM_THREADS":str(n),"OMP_PROC_BIND":"true"}.items():
  assert os.environ[k]==v,(k,os.environ.get(k),v)
 WORKERS={"worker_cpus":list(a),"worker_affinity_counts":list(b),"threads":n,
 "physical_group_counts":[sum(x//40==i for x in list(a)) for i in range(3)],
 "prefix32_group_counts":[sum(x//40==i for x in list(a)[:32]) for i in range(3)],
 "environment":{k:os.environ[k] for k in ("OMP_NUM_THREADS","OMP_THREAD_LIMIT","OMP_PROC_BIND","OMP_PLACES","OMP_WAIT_POLICY")}}
 placement=json.loads(os.environ["AMX_BENCH_CPU_PLAN"])
 assert list(a)==placement["worker_cpus"] and WORKERS["physical_group_counts"]==placement["physical_group_counts"]
 WORKERS["cpu_plan"]=placement
def install():
 assert Path("/.dockerenv").exists()
 from . import adapter as base,decode as decode_route
 from sglang.srt.models import kimi_linear as model
 for name in ("kda_head_reuse_20261202","kda_state_io_cw_20261202",
              "kda_budget_team_20261204","kda_paper_gpu_v7_audit","kda_paper_balanced_20261207",
              "kda_short_conv_20261127","kda_short_conv_fused_v2_20261128","kda_cache_vecnorm"):
  directory=BUILD/name
  if PREFILL_FLOW and name=="kda_head_reuse_20261202":
   directory=BUILD/os.environ["AMX_PREFILL_NATIVE_DIRECTORY"]
  if PREFILL_FLOW and name=="kda_paper_balanced_20261207":
   directory=BUILD/os.environ["AMX_PREFILL_GRAPH_DIRECTORY"]
  torch.ops.load_library(str(directory/(name+".so")))
 if os.environ.get("AMX_LLAMA_PREFILL")=="1":
  torch.ops.load_library(str(BUILD/"llama_cpp/stack/kda_llama_stack.so"))
 float_policy=os.environ.get("AMX_FLOAT_ENV_POLICY")
 if float_policy:
  from . import float_env
  float_env.install()
 graph=torch.ops.kda_paper_balanced_20261207
 warm_worker_batches=set();warm_prefill_lengths=set()
 cpp_clock=os.environ.get("AMX_DECODE_CPP_CLOCK")=="1"
 cache_policy=os.environ.get("AMX_DECODE_CACHE_POLICY","none")
 assert cache_policy in ("none","cold_all"),cache_policy
 layer_clock=os.environ.get("AMX_DECODE_LAYER_CLOCK")=="1"
 assert not layer_clock or (cache_policy=="cold_all" and cpp_clock)
 if cache_policy=="cold_all":
  from bench.decode_cache import ColdDecodeCache
  decode_route.BEFORE_KERNEL=ColdDecodeCache()
  if layer_clock:
   from bench.layer_clock import CacheExclusion
   decode_route.BEFORE_KERNEL=CacheExclusion(decode_route.BEFORE_KERNEL,_LAYER)
 def operator(*args,**kwargs):
  assert not kwargs and len(args)==20
  c=control();r=_LAYER.get();m=_MODEL.get();values=list(args)
  decode=bool(values[-3]);detail=bool(c.get("detail"))
  if not decode:
   name=c.get("prefill_variant",c["variant"])
   if name not in VARIANTS:raise ValueError("Unknown prefill variant: "+str(name))
   values[-2]=VARIANTS[name];values[-1]=False
  if r is not None and c.get("storage_audit"):
   names=("mixed_qkv","raw_gate","raw_beta","raw_norm_gate")
   r["raw_input_storage"]=[{"name":name,"shape":list(x.shape),"stride":list(x.stride()),"dtype":str(x.dtype),
     "logical_bytes":x.numel()*x.element_size(),"storage_bytes":x.untyped_storage().nbytes(),
     "storage_ptr":x.untyped_storage().data_ptr(),"storage_offset":x.storage_offset()}
     for name,x in zip(names,values)]
  if r is not None and c.get("capture"):
   path=Path(os.environ["AMX_PAPER_CAPTURE_DIR"])/str(c["sample"])
   path.mkdir(parents=True,exist_ok=True)
   target=path/("decode.pt" if decode else "prefill.pt")
   if not target.exists():
    torch.save({"args":[x.detach().clone() if isinstance(x,torch.Tensor) else x for x in values],
     "mode":m["mode"],"control":c},target)
  if m is not None and not decode and m["kda_calls"] in c.get("diagnostic_capture_ordinals",[]):
   ordinal=m["kda_calls"];copy=list(values)
   slot=int(values[12][0])
   copy[10]=values[10][slot:slot+1];copy[11]=values[11][slot:slot+1]
   copy[12]=torch.zeros_like(values[12])
   path=Path(c["diagnostic_capture_dir"]);path.mkdir(parents=True,exist_ok=True)
   torch.save({"args":[x.detach().clone() if isinstance(x,torch.Tensor) else x for x in copy],
       "ordinal":ordinal,"control":c},path/("core_"+str(ordinal)+".pt"))
  start=time.perf_counter_ns()
  if decode:
   decode_name=c["variant"]
   if decode_name not in decode_route.CONFIGS:raise ValueError("Unknown decode variant: "+str(decode_name))
   output,times=decode_route.forward(values,decode_name,detail)
  else:output,times=graph.forward(*values)
  elapsed=(time.perf_counter_ns()-start)/1e6
  if m is not None:m["kda_calls"]+=1;m["kda_operator_ms"]+=elapsed
  if PREFILL_FLOW and not decode:
   cpp=float(graph.cpp_clock())
   assert 0<cpp<=elapsed,("prefill C++ clock",cpp,elapsed,name)
   if m is not None:m["kda_cpp_ms"]+=cpp;m["prefill_cpp_calls"]+=1
   if r is not None:
    r["prefill_cpp_kernel_ms"]=cpp
    r["prefill_node"]=name;r["prefill_variant_id"]=VARIANTS[name]
  if r is not None:
   r["operator_calls"]+=1;r["operator_ms"]+=elapsed
   if decode and cpp_clock:r["decode_cpp_call_index"]=m["kda_calls"]-1
   if decode and cache_policy=="cold_all":
    r["decode_cache"]=dict(decode_route.BEFORE_KERNEL.last)
    r["outer_clocks_include_cache_preparation"]=True
   if not decode:
    r["operator_phase_ms"]={k:float(v) for k,v in zip(PHASES,graph.clocks())}
   elif times is not None:r["decode_native_diagnostic_ms"]=times.tolist()
  return output,times
 base.install(operator)
 oldlayer=model.KimiDecoderLayer.forward
 @functools.wraps(oldlayer)
 def layer(self,positions,hidden_states,forward_batch,zero_allocator):
  if getattr(self.self_attn,"layer_idx",-1)!=1:
   return oldlayer(self,positions,hidden_states,forward_batch,zero_allocator)
  c=control()
  r={"control":c,"mode":forward_batch.forward_mode.name,"tokens":int(positions.numel()),
   "batch_size":int(forward_batch.batch_size),
   "prefix_lens":None if forward_batch.extend_prefix_lens_cpu is None else list(forward_batch.extend_prefix_lens_cpu),
   "operator_calls":0,"operator_ms":0.,"operator_phase_ms":{}}
  if layer_clock:r.update(cache_excluded_ns=0,cache_excluded_calls=0)
  token=_LAYER.set(r);start=time.perf_counter_ns()
  try:
   return oldlayer(self,positions,hidden_states,forward_batch,zero_allocator)
  finally:
   r["layer_ms"]=(time.perf_counter_ns()-start)/1e6;_LAYER.reset(token)
   if sys.exc_info()[0] is None:assert r["operator_calls"]==1,r
   if layer_clock and r["mode"]=="DECODE" and sys.exc_info()[0] is None:
    assert r["cache_excluded_calls"]==1
    excluded=r["cache_excluded_ns"]/1e6
    assert r["decode_cache"]["preparation_ns"]<=r["cache_excluded_ns"]
    assert 0<excluded<r["operator_ms"]<=r["layer_ms"]
    r["layer_cache_excluded_ms"]=r["layer_ms"]-excluded
    r["operator_cache_excluded_ms"]=r["operator_ms"]-excluded
    r["layer_clock_scope"]="Complete layer wall time minus the full cache preparation hook; projections, kernel, norm, MLP and normal dispatch included"
   _MODEL.get()["layers"].append(r)
 model.KimiDecoderLayer.forward=layer
 oldmodel=model.KimiLinearForCausalLM.forward
 @functools.wraps(oldmodel)
 def whole(self,input_ids,positions,forward_batch,*args,**kwargs):
  if WORKERS is None:verify_workers()
  c=json.loads(CONTROL.read_text())
  enabled=bool(c.get("float_env_enabled",True))
  float_before=float_env.prepare(enabled) if float_policy else None
  before=counts(self)
  r={"control":c,"mode":forward_batch.forward_mode.name,"tokens":int(positions.numel()),
   "batch_size":int(forward_batch.batch_size),"kda_calls":0,"kda_operator_ms":0.,
   "counters_before":before,"workers":WORKERS,"layers":[],"kda_cpp_ms":0.,"prefill_cpp_calls":0}
  if cpp_clock:decode_route.OP.reset_cpp_clocks(r["mode"]=="DECODE")
  cache_before=decode_route.BEFORE_KERNEL.calls if cache_policy=="cold_all" else 0
  if float_policy:r["float_env_before"]=float_before
  trace=os.environ.get("AMX_PREFILL_LAYER_TRACE")=="1" and r["mode"]=="EXTEND"
  if trace:graph.trace_begin()
  token=_MODEL.set(r);start=time.perf_counter_ns()
  try:return oldmodel(self,input_ids,positions,forward_batch,*args,**kwargs)
  finally:
   r["model_ms"]=(time.perf_counter_ns()-start)/1e6;_MODEL.reset(token)
   r["counters_after"]=counts(self)
   if trace:r["all_prefill_cpp_ms"]=graph.trace_end()
   if float_policy:r["float_env_after"]=float_env.audit(enabled)
   if r["mode"]=="DECODE" and c.get("phase")=="warmup" and r["batch_size"] not in warm_worker_batches:
    verify_workers();warm_worker_batches.add(r["batch_size"])
    r["workers"]=WORKERS
   if PREFILL_FLOW and r["mode"]=="EXTEND" and c.get("phase")=="warmup" and r["tokens"] not in warm_prefill_lengths:
    verify_workers();warm_prefill_lengths.add(r["tokens"]);r["workers"]=WORKERS
   if os.environ.get("AMX_DECODE_FIXED_PROJECTION")=="1" and r["mode"]=="DECODE":
    from . import decode_projection
    r["gate_projection_verified_modules_for_batch"]=sum(v["batch"]==r["batch_size"] for v in decode_projection.VALIDATION)
    assert r["gate_projection_verified_modules_for_batch"]==20,r
    r["gate_projection"]="fixed_team_amx"
   if PREFILL_FLOW and r["mode"]=="EXTEND":assert r["prefill_cpp_calls"]==r["kda_calls"]==20,r
   r["decode_cache_policy"]=cache_policy
   if cache_policy=="cold_all" and r["mode"]=="DECODE":
    r["cold_decode_calls"]=decode_route.BEFORE_KERNEL.calls-cache_before
    assert r["cold_decode_calls"]==r["kda_calls"]==20,r
    r["outer_clocks_include_cache_preparation"]=True
   if r["counters_after"]["pool_misses"]>r["counters_before"]["pool_misses"]:
    from . import pool as pool_runtime
    r["pool_diagnostic"]=dict(pool_runtime.POOL.stats())
   if sys.exc_info()[0] is None:assert r["kda_calls"]==20 and len(r["layers"])==1,r
   for item in r.pop("layers"):
    if cpp_clock and r["mode"]=="DECODE":
     value,n=decode_route.OP.read_cpp_clock(item.pop("decode_cpp_call_index"))
     assert n==r["kda_calls"]==20,(n,r["kda_calls"])
     item["decode_cpp_kernel_ms"]=float(value);item["decode_cpp_recorded_calls"]=n
    append(TRACE,item)
   append(MTRACE,r)
 model.KimiLinearForCausalLM.forward=whole
 if os.environ.get("AMX_DECODE_FIXED_PROJECTION")=="1":
  from . import decode_projection
  decode_projection.install()
 print("PAPER_CLEAN_INSTRUMENTATION_READY",flush=True)
