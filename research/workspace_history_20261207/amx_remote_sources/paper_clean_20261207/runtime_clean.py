"""Serving clocks and audits; all trace IO follows model timer."""
import contextvars,ctypes,functools,json,os,sys,time
from pathlib import Path
import torch
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
CONTROL=Path(os.environ["AMX_HEAD_ABLATION_CONTROL"])
TRACE=Path(os.environ["AMX_HEAD_ABLATION_TRACE"]);MTRACE=Path(os.environ["AMX_PAPER_MODEL_TRACE"])
VARIANTS={"G":0,"S1":1,"S2":2,"S3":3,"S64":4,"Shared":5,"Uniform1":6}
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
 import pool_runtime,decode_route
 s=pool_runtime.POOL.stats()
 r={"head_growth":int(torch.ops.kda_head_reuse.scratch_growth_count()),
 "cw64_growth":int(torch.ops.kda_cw64.growth()),"team_growth":int(torch.ops.kda_budget_team.growth()),
 "graph_growth":int(torch.ops.kda_paper_clean.growth()),"gpu_growth":int(torch.ops.kda_paper_gpu_v7.growth()),
 "gpu_initialized_bytes":int(torch.ops.kda_paper_gpu_v7.initialized_bytes()),"pool_misses":int(s["misses"]),
 **{"decode_"+k:int(v) for k,v in decode_route.COUNTERS.items()}}
 arena=getattr(owner,"_amx_moe_workspace",None)
 if arena:
  assert arena.ids.data_ptr()==arena.ids_ptr and arena.data.data_ptr()==arena.data_ptr
  r.update(moe_reserve=arena.reserve_count,moe_ids_ptr=arena.ids_ptr,moe_data_ptr=arena.data_ptr,
   moe_ids_bytes=arena.ids.numel()*4,moe_data_bytes=arena.data.numel())
 return r
def verify_workers():
 global WORKERS
 requested=list(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
 n=len(requested);lib=ctypes.CDLL(str(ROOT/".cache/affinity_probe/probe.so"))
 a=(ctypes.c_int*n)();b=(ctypes.c_int*n)();lib.probe(a,b,ctypes.c_int(n))
 assert list(a)==requested and all(c==1 for c in b),(list(a),list(b),requested)
 assert torch.get_num_threads()==n
 for k,v in {"OMP_NUM_THREADS":str(n),"OMP_THREAD_LIMIT":str(n),"OMP_PROC_BIND":"true"}.items():
  assert os.environ[k]==v,(k,os.environ.get(k),v)
 WORKERS={"worker_cpus":list(a),"worker_affinity_counts":list(b),"threads":n,
 "prefix32_domain_counts":[sum(x//40==i for x in list(a)[:32]) for i in range(3)],
 "environment":{k:os.environ[k] for k in ("OMP_NUM_THREADS","OMP_THREAD_LIMIT","OMP_PROC_BIND","OMP_PLACES","OMP_WAIT_POLICY")}}
 assert WORKERS["prefix32_domain_counts"]==[11,11,10]
def install():
 assert Path("/.dockerenv").exists()
 sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"))
 sys.path.insert(0,str(ROOT/"research/kda_system/decode_paper_20261203/frozen_runtime_inputs/decode_custom_20261202"))
 import runtime_ab as base,decode_route
 from sglang.srt.models import kimi_linear as model
 for rel in ("kda_head_reuse_20261202/kda_head_reuse_20261202.so",
 "kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
 "kda_budget_team_20261204/kda_budget_team_20261204.so",
 "kda_paper_clean_20261207/kda_paper_gpu_v7_audit.so","kda_paper_clean_20261207/kda_paper_clean_20261207.so"):
  torch.ops.load_library(str(ROOT/".cache/torch_extensions"/rel))
 graph=torch.ops.kda_paper_clean
 base.variant=lambda:VARIANTS.get(control()["variant"],3)
 def operator(*args,**kwargs):
  assert not kwargs and len(args)==20
  c=control();r=_LAYER.get();m=_MODEL.get();values=list(args)
  decode=bool(values[-3]);detail=bool(c.get("detail"))
  if not decode:
   name=c.get("prefill_variant",c["variant"])
   if name not in VARIANTS:name="S3"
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
  start=time.perf_counter_ns()
  if decode:
   decode_name=c["variant"] if c["variant"] in decode_route.CONFIGS else "Base"
   output,times=decode_route.forward(values,decode_name,detail)
  else:output,times=graph.forward(*values)
  elapsed=(time.perf_counter_ns()-start)/1e6
  if m is not None:m["kda_calls"]+=1;m["kda_operator_ms"]+=elapsed
  if r is not None:
   r["operator_calls"]+=1;r["operator_ms"]+=elapsed
   if not decode:
    r["operator_phase_ms"]={k:float(v) for k,v in zip(PHASES,graph.clocks())}
   elif times is not None:r["decode_native_diagnostic_ms"]=times.tolist()
  return output,times
 torch.ops.kda_graph_ab_v2.forward=operator
 torch.ops.kda_graph_ab_v2.reserve_forward_workspace=graph.reserve_forward_workspace
 # Diagnostic projection/metadata hooks check a context flag; no timing in main.
 def timed(original,key):
  @functools.wraps(original)
  def wrap(*args,**kwargs):
   r=_LAYER.get()
   if r is None or not r["control"].get("detail"):return original(*args,**kwargs)
   t=time.perf_counter_ns()
   result=original(*args,**kwargs)
   r.setdefault("detail_ms",{}).setdefault(key,0.)
   r["detail_ms"][key]+=(time.perf_counter_ns()-t)/1e6
   return result
  return wrap
 model.KimiDeltaAttention.forward_qkvbfg_fused=timed(model.KimiDeltaAttention.forward_qkvbfg_fused,"input_proj")
 model.KimiDeltaAttention.forward_qkvbfg=timed(model.KimiDeltaAttention.forward_qkvbfg,"input_proj")
 base._arguments=timed(base._arguments,"seq_meta")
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
  token=_LAYER.set(r);start=time.perf_counter_ns()
  try:
   if not c.get("detail"):return oldlayer(self,positions,hidden_states,forward_batch,zero_allocator)
   # Exact same layer actions as installed forward, each action timed.
   r["detail_ms"]={}
   for key,action in (
    ("attention_prepare",lambda x:self.attn_boundary.prepare(x,forward_batch)),
    ("attention",lambda x:self.self_attn(hidden_states=x,positions=positions,forward_batch=forward_batch,zero_allocator=zero_allocator)),
    ("attention_finish",lambda x:self.attn_boundary.finish(x,forward_batch)),
    ("ffn_prepare",lambda x:self.ffn_boundary.prepare(x,forward_batch)),
    ("moe",lambda x:self.mlp(x)),
    ("ffn_finish",lambda x:self.ffn_boundary.finish(x,forward_batch))):
    t=time.perf_counter_ns();hidden_states=action(hidden_states)
    r["detail_ms"][key]=(time.perf_counter_ns()-t)/1e6
   return hidden_states
  finally:
   r["layer_ms"]=(time.perf_counter_ns()-start)/1e6;_LAYER.reset(token)
   if sys.exc_info()[0] is None:assert r["operator_calls"]==1,r
   _MODEL.get()["layers"].append(r)
 model.KimiDecoderLayer.forward=layer
 oldmodel=model.KimiLinearForCausalLM.forward
 @functools.wraps(oldmodel)
 def whole(self,input_ids,positions,forward_batch,*args,**kwargs):
  if WORKERS is None:verify_workers()
  c=json.loads(CONTROL.read_text());before=counts(self)
  r={"control":c,"mode":forward_batch.forward_mode.name,"tokens":int(positions.numel()),
   "batch_size":int(forward_batch.batch_size),"kda_calls":0,"kda_operator_ms":0.,
   "counters_before":before,"workers":WORKERS,"layers":[]}
  token=_MODEL.set(r);start=time.perf_counter_ns()
  try:return oldmodel(self,input_ids,positions,forward_batch,*args,**kwargs)
  finally:
   r["model_ms"]=(time.perf_counter_ns()-start)/1e6;_MODEL.reset(token)
   r["counters_after"]=counts(self)
   if r["counters_after"]["pool_misses"]>r["counters_before"]["pool_misses"]:
    import pool_runtime
    r["pool_diagnostic"]=dict(pool_runtime.POOL.stats())
   if sys.exc_info()[0] is None:assert r["kda_calls"]==20 and len(r["layers"])==1,r
   for item in r.pop("layers"):append(TRACE,item)
   append(MTRACE,r)
 model.KimiLinearForCausalLM.forward=whole
 print("PAPER_CLEAN_INSTRUMENTATION_READY",flush=True)
