"""Shared exact-capture setup for isolated Docker experiments."""
from pathlib import Path
import hashlib,json,os,sys
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OLD=ROOT/"research/kda_system/core_scaling_20261204"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup(n):
 assert Path("/.dockerenv").exists()
 sys.path.insert(0,str(ROOT/"research/kda_system"))
 from balanced_affinity import cpus_for
 cpus=sorted(cpus_for(n));os.sched_setaffinity(0,cpus)
 assert os.environ["OMP_PLACES"]==",".join("{"+str(c)+"}" for c in cpus)
 import torch
 torch.set_num_threads(n);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
 sys.path.insert(0,str(OLD))
 import core_binding
 workers=core_binding.inspect_static(n)
 manifest=json.loads((OLD/"frozen_inputs/manifest.json").read_text())
 for rel in (
  ".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so",
  ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
  ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
  ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
  ".cache/torch_extensions/kda_paper_prefill_20261203/kda_paper_prefill_20261203.so"):
  assert sha(ROOT/rel)==manifest[rel];torch.ops.load_library(str(ROOT/rel))
 build=ROOT/".cache/torch_extensions/kda_adaptive_20261204"
 receipt=json.loads((build/"receipt.json").read_text())
 assert sha(build/"kda_adaptive_20261204.so")==receipt["binary_sha256"]
 torch.ops.load_library(str(build/"kda_adaptive_20261204.so"))
 return torch,workers,receipt,manifest
def exact(torch):
 capture=ROOT/"reports/kda_system/core_scaling_20261204/captures/L16384.pt"
 nr=json.loads((ROOT/"reports/kda_system/core_scaling_20261204/numerical_validation.json").read_text())
 assert sha(capture)==nr["capture_sha256"]
 torch.ops.load_library(str(ROOT/".cache/experiment_build/core_worker_audit_20261204/kda_worker_inputs_20261204.so"))
 raw=torch.load(capture,map_location="cpu",weights_only=False)["args"]
 raw[10]=raw[10].clone();raw[11]=raw[11].clone()
 vals=list(torch.ops.kda_worker_inputs.prepare(*raw,False))
 return vals,raw,sha(capture)
def call(torch,vals,name,W=8,profile=False):
 if name=="frozen":
  return (torch.ops.kda_head_reuse.profile_prefill if profile else torch.ops.kda_head_reuse.prefill)(*vals,32,2,W,0,2,0,True)
 policy={"uniform1":1,"balanced":2,"queue32":3}[name]
 return torch.ops.kda_adaptive.forward(*vals,policy,W,profile)
def env_for(n):
 sys.path.insert(0,str(ROOT/"research/kda_system"))
 from balanced_affinity import cpus_for
 cpus=sorted(cpus_for(n))
 env={**os.environ,"OMP_NUM_THREADS":str(n),"MKL_NUM_THREADS":str(n),
  "OMP_PLACES":",".join("{"+str(c)+"}" for c in cpus),"OMP_PROC_BIND":"true",
  "OMP_THREAD_LIMIT":str(n),"AMX_CORE_STATIC_CORES":str(n),
  "OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1","LD_PRELOAD":""}
 for k in ("OMP_WAIT_POLICY","GOMP_CPU_AFFINITY","DNNL_VERBOSE","ONEDNN_VERBOSE","DNNL_JIT_DUMP","ONEDNN_JIT_DUMP"):env.pop(k,None)
 return env
