"""Docker-only C/W factorial replay + phase observers + state cache sensitivity."""
from pathlib import Path
import argparse,ctypes,datetime,hashlib,importlib.util,json,math,os,random,statistics,sys,time
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);args=p.parse_args()
ROOT=Path("/workspace");OUT=ROOT/"reports/kda_system/state_io_cw_study_20261202";OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
cpus=cpus_for(64);assert set(cpus)<=os.sched_getaffinity(0);os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS="64",MKL_NUM_THREADS="64")
for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY"):os.environ.pop(key,None)
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
binding=torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
B=ROOT/".cache/torch_extensions/kda_state_io_cw_20261202"
torch.ops.load_library(str(B/"kda_state_io_cw_20261202.so"))
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so"))
OPS={C:getattr(torch.ops,"kda_cw"+str(C)) for C in (16,32,64,128)}
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so")
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,512<<20);assert pool.reserve(4096*32*128*2,8);pool.activate()
TRACE=ROOT/"reports/kda_system/cooperative_head_20261130/fused_gate_20261201/capture_20261201T021443Z/raw_a3b_layer1_4096.pt"
data=torch.load(TRACE,map_location="cpu",weights_only=False);T,H,D=data["q"].shape
assert (T,H,D)==(4096,32,128)
joined=torch.cat([data[name].reshape(T,H*D) for name in ("q","k","v")],dim=1)
q,k,v=(joined.narrow(1,part*H*D,H*D).view(T,H,D) for part in range(3))
raw=data["raw_gate"].reshape(T,H,D).float();bias=data["dt_bias"].reshape(1,H,D).float()
factor=data["A_log"].reshape(1,H,1).float().exp();gate=(-torch.nn.functional.softplus(raw+bias)*factor).contiguous()
beta=data["raw_beta"].float().sigmoid().contiguous();initial=data["initial_state"].clone()
state=initial.clone();indices=data["idx"].to(torch.int32).contiguous();cu=data["cu"].to(torch.int32).contiguous()
rng=random.Random(args.seed);checks=[];windows=[];profiles=[];controls=[];cross=[]
CONFIGS=[(C,W) for C in (16,32,64,128) for W in (1,2,4,8,16)]
for C in OPS:
 for length in (33,257,4096):
  bounds=torch.tensor([0,length],dtype=torch.int32)
  refstate=initial.clone()
  reference,_=torch.ops.kda_state_io_reference.prefill(q[:length],k[:length],v[:length],gate[:length],beta[:length],refstate,indices,bounds,C)
  for W in (1,2,4,8,16):
   ss=initial.clone()
   oo,_=OPS[C].prefill(q[:length],k[:length],v[:length],gate[:length],beta[:length],ss,indices,bounds,C,2,W,0,2,0,True,0)
   # Same-C frozen generic reference; chunk-size numerical boundaries are retained.
   assert torch.equal(oo.view(torch.int16),reference.view(torch.int16)) and torch.equal(ss.view(torch.int32),refstate.view(torch.int32)),(C,W,length)
   checks.append({"type":"same_C_reference","C":C,"W":W,"length":length,"bitwise":True})
  if C==32:
   oldstate=initial.clone()
   old,_=torch.ops.kda_head_reuse.prefill(q[:length],k[:length],v[:length],gate[:length],beta[:length],oldstate,indices,bounds,32,2,8,0,2,0,True)
   assert torch.equal(old.view(torch.int16),reference.view(torch.int16)) and torch.equal(oldstate.view(torch.int32),refstate.view(torch.int32))
   checks.append({"type":"delivered_C32","length":length,"bitwise":True})
# Check profiler and cache controls preserve outputs and states.
for C in (32,64):
 ss=initial.clone();reference,_=OPS[C].prefill(q,k,v,gate,beta,ss,indices,cu,C,2,8,0,2,0,True,0)
 for mode in (0,1,2):
  tt=initial.clone();oo,_,mm=OPS[C].profile_prefill(q,k,v,gate,beta,tt,indices,cu,C,2,8,0,2,0,True,mode)
  assert torch.equal(oo.view(torch.int16),reference.view(torch.int16)) and torch.equal(tt.view(torch.int32),ss.view(torch.int32))
  checks.append({"type":"profile_cache_control","C":C,"mode":mode,"bitwise":True})
def measure(C,W,profile=False,mode=0):
 state.copy_(initial)
 fn=OPS[C].profile_prefill if profile else OPS[C].prefill
 c0=time.process_time_ns();t0=time.perf_counter_ns()
 result=fn(q,k,v,gate,beta,state,indices,cu,C,2,W,0,2,0,True,mode)
 row={"C":C,"W":W,"mode":mode,"wall_ms":(time.perf_counter_ns()-t0)/1e6,
      "cpu_ms":(time.process_time_ns()-c0)/1e6}
 if profile:
  row["workers"]=result[2].tolist()
  assert sorted(int(x[0]) for x in row["workers"])==sorted(cpus)
  assert all(x[8]==1 for x in row["workers"])
  assert sum(x[9]+x[19] for x in row["workers"])==H*2*(T//C)
 del result
 return row
def burst(C,W):
 rr=[measure(C,W) for _ in range(3)]
 return {"wall_ms":statistics.median(x["wall_ms"] for x in rr),"calls":rr}
for C,W in CONFIGS:
 for _ in range(3):measure(C,W)
growth_before={C:OPS[C].growth() for C in OPS}
for step in range(8):
 order=CONFIGS[:];rng.shuffle(order)
 for C,W in order:
  samples=[burst(C,ww) for ww in (1,W,1)]
  baseline=(samples[0]["wall_ms"]+samples[2]["wall_ms"])/2;candidate=samples[1]["wall_ms"]
  windows.append({"step":step,"C":C,"W":W,"samples":samples,"baseline_ms":baseline,
    "candidate_ms":candidate,"speedup":baseline/candidate,
    "aa":abs(samples[0]["wall_ms"]-samples[2]["wall_ms"])/baseline})
 print("CW_ROUND",args.seed,step,flush=True)
# Separate paired comparisons of C at W1 against C32/W1.
for step in range(8):
 for C in rng.sample(list(OPS),len(OPS)):
  samples=[burst(cc,1) for cc in (32,C,32)]
  baseline=(samples[0]["wall_ms"]+samples[2]["wall_ms"])/2
  cross.append({"step":step,"C":C,"samples":samples,"speedup":baseline/samples[1]["wall_ms"],
     "aa":abs(samples[0]["wall_ms"]-samples[2]["wall_ms"])/baseline})
growth_after={C:OPS[C].growth() for C in OPS};assert growth_before==growth_after
for step in range(4):
 for C,W in rng.sample(CONFIGS,len(CONFIGS)):
  row=measure(C,W,True);row["step"]=step;profiles.append(row)
 print("PHASE_ROUND",args.seed,step,flush=True)
control_configs=[(C,W,mode) for C in (32,64) for W in (1,4,8) for mode in (0,1,2)]
for step in range(4):
 for C,W,mode in rng.sample(control_configs,len(control_configs)):
  row=measure(C,W,True,mode);row["step"]=step;controls.append(row)
# PMU permission probe only; never changes kernel/perf settings.
libc=ctypes.CDLL(None,use_errno=True);attr=ctypes.create_string_buffer(128)
import struct
struct.pack_into("IIQQQQQ",attr,0,0,128,0,0,0,0,(1<<0)|(1<<5)|(1<<6))
fd=libc.syscall(298,ctypes.byref(attr),0,-1,-1,0)
pmu={"perf_event_open_fd":fd,"errno":ctypes.get_errno() if fd<0 else 0,
     "perf_event_paranoid":Path("/proc/sys/kernel/perf_event_paranoid").read_text().strip()}
if fd>=0:os.close(fd)
summary={}
for C,W in CONFIGS:
 rr=[x for x in windows if (x["C"],x["W"])==(C,W)]
 summary[f"C{C}W{W}"]={"wall_ms":statistics.median(x["candidate_ms"] for x in rr),
    "speedup_gm":math.exp(statistics.mean(math.log(x["speedup"]) for x in rr)),
    "aa_max":max(x["aa"] for x in rr),"aa_median":statistics.median(x["aa"] for x in rr),"n":len(rr)}
result={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"seed":args.seed,
 "scope":"captured A3B layer1 4096-token core, 64 physical workers, pv2; no serving/e2e claim",
 "binding":binding,"cpus":cpus,"qkv_strides":[list(x.stride()) for x in (q,k,v)],
 "receipt":json.loads((B/"receipt.json").read_text()),"trace_sha256":hashlib.sha256(TRACE.read_bytes()).hexdigest(),
 "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "configs":CONFIGS,"summary":summary,"windows":windows,"cross_C":cross,"profiles":profiles,"controls":controls,
 "phase_names":["state_pack","incoming","solve","delta_pack","readout","output_write","delta_transpose","state_decay","outgoing"],
 "profile_layout":"worker [cpu,domain,team,rank,prep_ms,consume_ms,wait_ms,loop_ms,affinity_count,first_count,first_9_phase_ms,inner_count,inner_9_phase_ms]",
 "prepared_bytes":{C:OPS[C].prepared_bytes() for C in OPS},
 "validations":checks,"steady_scratch_growths":{C:growth_after[C]-growth_before[C] for C in OPS},"pmu":pmu,
 "limits":["No reserved CPUs; preserve all A/A and raw bursts","phase clocks are observer worker wall clocks including instrumentation and preemption",
 "cache conditioning is outside phase clocks; control core wall includes it and is not a performance candidate",
 "different C retains different BF16 quantization boundaries; same-C reference validated"]}
(OUT/f"run_seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
pool.deactivate()
print("CW_COMPLETE",args.seed,json.dumps(summary),"PMU",json.dumps(pmu),flush=True)
