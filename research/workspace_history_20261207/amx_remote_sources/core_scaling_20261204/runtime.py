"""In-situ selected KDA kernel/layer and full-model prefill clocks. Docker only."""
import contextvars,ctypes,functools,json,os,sys,time
from pathlib import Path
import torch
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
CONTROL=Path(os.environ["AMX_HEAD_ABLATION_CONTROL"]);TRACE=Path(os.environ["AMX_HEAD_ABLATION_TRACE"])
MODEL_TRACE=Path(os.environ["AMX_PAPER_MODEL_TRACE"])
VARIANTS={"G":0,"S3":3,"Base":3,"FuseRow1":3}
PHASES=("prepare","short_conv","gate_beta","recurrence","gated_norm")
_MODEL=contextvars.ContextVar("paper_model",default=None)
_LAYER=contextvars.ContextVar("paper_layer",default=None)
WORKERS=None
import core_binding
import decode_route
def control():
 record=_MODEL.get()
 return record["control"] if record is not None else json.loads(CONTROL.read_text())
def append(path,row):
 with path.open("a") as f:f.write(json.dumps(row,separators=(",",":"))+"\n")
def counts():
 import pool_runtime
 s=pool_runtime.POOL.stats()
 return {"head_growth":int(torch.ops.kda_head_reuse.scratch_growth_count()),
         "cw64_growth":int(torch.ops.kda_cw64.growth()),
         "pool_misses":int(s["misses"]),"pool_cached_bytes":int(s["cached_bytes"]),
         "decode_packs":decode_route.COUNTERS["packs"],"decode_workspace":decode_route.COUNTERS["workspace_allocations"]}
def verify_workers():
 global WORKERS
 requested=list(map(int,os.environ["SGLANG_CPU_OMP_THREADS_BIND"].split(",")))
 n=len(requested);lib=ctypes.CDLL(str(ROOT/".cache/affinity_probe/probe.so"))
 a=(ctypes.c_int*n)();b=(ctypes.c_int*n)();lib.probe(a,b,ctypes.c_int(n))
 assert sorted(a)==sorted(requested) and all(c==1 for c in b),(list(a),list(b),requested)
 WORKERS={"worker_cpus":list(a),"worker_affinity_counts":list(b),"threads":torch.get_num_threads(),
          "OMP_WAIT_POLICY":os.environ.get("OMP_WAIT_POLICY","unset(runtime default)")}
 assert WORKERS["threads"]==n
def install():
 assert Path("/.dockerenv").exists()
 sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"))
 import runtime_ab as base
 from sglang.srt.models import kimi_linear as model
 for rel in (".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so",
             ".cache/torch_extensions/kda_state_io_cw_20261202/kda_state_io_cw_20261202.so",
             ".cache/torch_extensions/kda_paper_prefill_20261203/kda_paper_prefill_20261203.so"):
  torch.ops.load_library(str(ROOT/rel))
 graph=torch.ops.kda_paper_prefill
 base.variant=lambda:VARIANTS[control()["variant"]]
 def operator(*args,**kwargs):
  assert not kwargs and len(args)==20
  c=control();record=_LAYER.get();m=_MODEL.get()
  values=list(args);values[-2]=VARIANTS[c["variant"]];values[-1]=bool(record is not None)
  if record is not None and c.get("capture"):
   # Outside the native clock; this is a pilot-only request.
   saved=[x.detach().clone() if isinstance(x,torch.Tensor) else x for x in values[:-2]]
   path=Path(os.environ["AMX_PAPER_CAPTURE_DIR"])/("L"+str(values[0].size(0))+".pt")
   path.parent.mkdir(exist_ok=True,parents=True)
   torch.save({"args":saved,"control":c,"original_strides":[list(x.stride()) if isinstance(x,torch.Tensor) else None for x in values[:-2]]},path)
  started=time.perf_counter_ns()
  if bool(values[-3]):
   decode_variant=c["variant"] if c["variant"] in ("Base","FuseRow1") else "Base"
   output,times=decode_route.forward(values,decode_variant,False)
  else:
   output,times=graph.forward(*values)
  elapsed=(time.perf_counter_ns()-started)/1e6
  if m is not None:
   m["kda_calls"]+=1;m["kda_graph_wall_ms"]+=elapsed
  if record is not None:
   record["operator_calls"]+=1;record["operator_wall_ms"]+=elapsed
   record["timing_boundary"]="complete_decode_operator" if bool(values[-3]) else "prefill_recurrence"
   if times is not None:
    assert times.numel()==5
    for key,value in zip(PHASES,times.tolist()):record["operator_phase_ms"][key]+=float(value)
  return output,times
 torch.ops.kda_graph_ab_v2.forward=operator
 torch.ops.kda_graph_ab_v2.reserve_forward_workspace=graph.reserve_forward_workspace
 original_layer=model.KimiDecoderLayer.forward
 @functools.wraps(original_layer)
 def layer(self,positions,hidden_states,forward_batch,zero_allocator):
  if getattr(self.self_attn,"layer_idx",-1)!=1:
   return original_layer(self,positions,hidden_states,forward_batch,zero_allocator)
  c=control()
  r={"control":dict(c),"case":c["case"],"arm":c["arm"],"phase":c["phase"],"variant":c["variant"],
     "mode":forward_batch.forward_mode.name,"tokens":int(positions.numel()),"batch_size":int(forward_batch.batch_size),
     "prefix_lens":None if forward_batch.extend_prefix_lens_cpu is None else list(forward_batch.extend_prefix_lens_cpu),
     "operator_calls":0,"operator_wall_ms":0.,"operator_phase_ms":{p:0. for p in PHASES}}
  token=_LAYER.set(r);start=time.perf_counter_ns()
  try:return original_layer(self,positions,hidden_states,forward_batch,zero_allocator)
  finally:
   r["layer_ms"]=(time.perf_counter_ns()-start)/1e6;_LAYER.reset(token)
   assert r["operator_calls"]==1,r
   append(TRACE,r)
 model.KimiDecoderLayer.forward=layer
 original_model=model.KimiLinearForCausalLM.forward
 @functools.wraps(original_model)
 def whole(self,input_ids,positions,forward_batch,*args,**kwargs):
  global WORKERS
  c=json.loads(CONTROL.read_text())
  WORKERS=core_binding.inspect_static(int(c["cores"]))
  before=counts()
  r={"control":c,"mode":forward_batch.forward_mode.name,"tokens":int(positions.numel()),
     "batch_size":int(forward_batch.batch_size),"kda_calls":0,"kda_graph_wall_ms":0.,
     "counters_before":before,"workers":WORKERS}
  token=_MODEL.set(r);start=time.perf_counter_ns()
  try:return original_model(self,input_ids,positions,forward_batch,*args,**kwargs)
  finally:
   r["model_ms"]=(time.perf_counter_ns()-start)/1e6;_MODEL.reset(token)
   r["counters_after"]=counts()
   append(MODEL_TRACE,r)
 model.KimiLinearForCausalLM.forward=whole
 print("PAPER_PREFILL_INSTRUMENTATION_READY",flush=True)
