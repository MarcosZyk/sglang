"""Validate routing and replay the same captured core input, Docker only."""
from pathlib import Path
import argparse,datetime,hashlib,json,math,os,random,statistics,sys,time
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,default=31);args=p.parse_args()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/three_step_ablation_20261202";OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
cpus=cpus_for(64);os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS="64",MKL_NUM_THREADS="64")
for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY"):os.environ.pop(key,None)
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
binding=torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
for name,file in (
 ("kda_short_conv_20261127","kda_short_conv_20261127"),
 ("kda_short_conv_fused_v2_20261128","kda_short_conv_fused_v2_20261128"),
 ("kda_gpu_port_v7_20261201","kda_gpu_port_v7"),
 ("kda_cache_vecnorm_20261201","kda_cache_vecnorm"),
 ("kda_graph_ab_v2_20261201","kda_graph_ab_v2_20261201"),
 ("kda_head_reuse_20261202","kda_head_reuse_20261202"),
 ("kda_three_step_20261202","kda_three_step_20261202"),
 ("kda_state_io_cw_20261202","kda_state_io_cw_20261202")):
 torch.ops.load_library(str(ROOT/".cache/torch_extensions"/name/(file+".so")))
def error(a,b):
 delta=a.double()-b.double()
 return {"bitwise":bool(torch.equal(a,b)),"max_abs":float(delta.abs().max()),
 "nrms":float(delta.square().mean().sqrt()/b.double().square().mean().sqrt().clamp_min(1e-12)),
 "finite":bool(torch.isfinite(a).all())}
graph_checks=[]
if args.seed==31:
 for lengths,H,decode,safe in (([16],2,False,False),([33],2,False,False),
 ([65,33],2,False,True),([1024],32,False,False),([4096],32,False,False),
 ([8192],32,False,True),([1],32,True,False),([1,1],4,True,True)):
  T=sum(lengths);torch.manual_seed(120231+T+H)
  channels=3*H*128
  mixed=torch.randn(T,channels).bfloat16()
  raw_gate=torch.randn(T,H*128).bfloat16();raw_beta=torch.randn(T,H).bfloat16()
  norm_gate=torch.randn(T,H*128).bfloat16()
  conv_weight=torch.randn(channels,4)*.02;A_log=torch.randn(H)*.1
  dt_bias=torch.randn(H*128)*.1
  norm_weight=(torch.randn(128)*.05+1).bfloat16();norm_bias=(torch.randn(128)*.01).bfloat16()
  conv_initial=torch.randn(len(lengths)+1,channels,3)*.05
  initial=torch.randn(len(lengths)+1,H,128,128)*.01
  idx=torch.arange(len(lengths),dtype=torch.int32)
  cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
  prefix=torch.zeros(len(lengths),dtype=torch.int32)
  begin=(mixed,raw_gate,raw_beta,norm_gate,conv_weight,None,A_log,dt_bias,norm_weight,norm_bias)
  end=(idx,cu,prefix,-5.0 if safe else float("nan"),1e-6,decode)
  def run(graph,variant):
   conv=conv_initial.clone();ss=initial.clone()
   graph.reserve_forward_workspace(mixed,T,H)
   oo,tt=graph.forward(*begin,conv,ss,*end,variant,False)
   assert tt is None
   return oo,conv,ss
  old=run(torch.ops.kda_graph_ab_v2,1)
  gpu=run(torch.ops.kda_graph_ab_v2,0) if not decode else old
  vals={}
  for variant,label in enumerate(("G","S1","S2","S3")):
   got=run(torch.ops.kda_three_step,variant)
   ref=gpu if variant==0 else old
   same=[error(a,b) for a,b in zip(got,ref)]
   assert all(x["bitwise"] for x in same),(T,H,label,same)
   vals[label]=got
   graph_checks.append({"lengths":lengths,"H":H,"decode":decode,"safe":safe,
    "variant":label,"exact_reference":same})
  cross=[error(a,b) for a,b in zip(vals["S1"],vals["G"])]
  assert all(x["finite"] and x["nrms"]<.03 for x in cross)
  graph_checks.append({"lengths":lengths,"H":H,"decode":decode,"safe":safe,
   "type":"AMX_vs_GPU_flow","errors":cross,"nrms_tolerance":.03})
  print("THREE_STEP_GRAPH_VALID",T,H,decode,safe,flush=True)
TRACE=ROOT/"reports/kda_system/cooperative_head_20261130/fused_gate_20261201/capture_20261201T021443Z/raw_a3b_layer1_4096.pt"
data=torch.load(TRACE,map_location="cpu",weights_only=False);T,H,D=data["q"].shape
assert (T,H,D)==(4096,32,128)
joined=torch.cat([data[name].reshape(T,H*D) for name in ("q","k","v")],dim=1)
q,k,v=(joined.narrow(1,part*H*D,H*D).view(T,H,D) for part in range(3))
raw=data["raw_gate"].reshape(T,H,D).float();bias=data["dt_bias"].reshape(1,H,D).float()
factor=data["A_log"].reshape(1,H,1).float().exp()
gate=(-torch.nn.functional.softplus(raw+bias)*factor).contiguous()
beta=data["raw_beta"].float().sigmoid().contiguous()
prefix=gate.view(T//64,64,H,D).cumsum(1).view(T,H,D).contiguous()
initial=data["initial_state"].clone();state=initial.clone()
idx=data["idx"].to(torch.int32).contiguous();cu=data["cu"].to(torch.int32).contiguous()
def call(label):
 if label=="G":
  return torch.ops.kda_gpu_port_v7.core_prefill_prefix(q,k,v,prefix,beta,state,idx,cu,64,True,False,False)
 if label=="S64":
  return torch.ops.kda_cw64.prefill(q,k,v,gate,beta,state,idx,cu,64,1,1,0,1,0,True,0)
 pv,W,mode={"S1":(1,1,1),"S2":(1,8,2),"S3":(2,8,2)}[label]
 return torch.ops.kda_head_reuse.prefill(q,k,v,gate,beta,state,idx,cu,32,pv,W,0,mode,0,True)
core_checks=[];results={}
for label in ("G","S64","S1","S2","S3"):
 state.copy_(initial);out=call(label)[0];results[label]=(out.clone(),state.clone())
for label in ("S2","S3"):
 errs=[error(a,b) for a,b in zip(results[label],results["S1"])]
 assert all(x["bitwise"] for x in errs)
 core_checks.append({"variant":label,"reference":"S1","errors":errs})
for label in ("S64","S1"):
 errs=[error(a,b) for a,b in zip(results[label],results["G"])]
 assert all(x["finite"] and x["nrms"]<.03 for x in errs),(label,errs)
 core_checks.append({"variant":label,"reference":"G","errors":errs,"nrms_tolerance":.03})
# C64 control is checked against the same-C serial generic reference.
ss=initial.clone()
ref,_=torch.ops.kda_state_io_reference.prefill(q,k,v,gate,beta,ss,idx,cu,64)
errs=[error(a,b) for a,b in zip(results["S64"],(ref,ss))]
assert all(x["bitwise"] for x in errs);core_checks.append({"variant":"S64","reference":"same_C64_serial_reference","errors":errs})
def measure(label):
 state.copy_(initial)
 t0=time.perf_counter_ns();result=call(label)
 row={"variant":label,"wall_ms":(time.perf_counter_ns()-t0)/1e6}
 del result
 return row
def burst(label):
 rr=[measure(label) for _ in range(3)]
 return {"wall_ms":statistics.median(r["wall_ms"] for r in rr),"calls":rr}
for label in results:
 for _ in range(4):measure(label)
growth_before=[torch.ops.kda_head_reuse.scratch_growth_count(),torch.ops.kda_cw64.growth()]
rng=random.Random(args.seed)
pairs=(("G","S64"),("S64","S1"),("G","S1"),("S1","S2"),("S2","S3"),("G","S3"))
rows=[]
for rep in range(8):
 order=list(pairs);rng.shuffle(order)
 for base,cand in order:
  samples=[burst(x) for x in (base,cand,base)]
  b=(samples[0]["wall_ms"]+samples[2]["wall_ms"])/2
  rows.append({"round":rep,"baseline":base,"candidate":cand,"samples":samples,
   "baseline_ms":b,"candidate_ms":samples[1]["wall_ms"],"speedup":b/samples[1]["wall_ms"],
   "aa":abs(samples[0]["wall_ms"]-samples[2]["wall_ms"])/b})
 print("THREE_STEP_REPLAY_ROUND",args.seed,rep,flush=True)
growth_after=[torch.ops.kda_head_reuse.scratch_growth_count(),torch.ops.kda_cw64.growth()]
assert growth_before==growth_after
result={"complete":True,"seed":args.seed,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "scope":"captured A3B layer1 core 4096/H32/D128/B1, 64 physical workers; core-only, no e2e",
 "timer":"recurrence core API wall; G prefix precomputed outside timer as in serving",
 "graph_checks":graph_checks,"core_checks":core_checks,"rows":rows,
 "cpus":cpus,"binding":binding,"growth_before":growth_before,"growth_after":growth_after,
 "trace_sha256":hashlib.sha256(TRACE.read_bytes()).hexdigest(),
 "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "graph_receipt":json.loads((ROOT/".cache/torch_extensions/kda_three_step_20261202/receipt.json").read_text())}
(OUT/f"replay_seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
print("THREE_STEP_REPLAY_COMPLETE",args.seed,core_checks,flush=True)
