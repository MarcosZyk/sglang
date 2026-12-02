"""Docker-only corrected-core private window sweep; captured A3B layer1 replay."""
from pathlib import Path
import argparse,datetime,hashlib,importlib.util,json,math,os,random,statistics,sys,time
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);args=p.parse_args()
ROOT=Path("/workspace");sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
cpus=cpus_for(64);assert set(cpus)<=os.sched_getaffinity(0);os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS="64",MKL_NUM_THREADS="64")
for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY"):os.environ.pop(key,None)
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
binding=torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
B=ROOT/".cache/torch_extensions/kda_head_reuse_20261202"
torch.ops.load_library(str(B/"kda_head_reuse_20261202.so"));op=torch.ops.kda_head_reuse
spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so")
pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
assert pool.install(1<<20,512<<20);assert pool.reserve(4096*32*128*2,8);pool.activate()
TRACE=ROOT/"reports/kda_system/cooperative_head_20261130/fused_gate_20261201/capture_20261201T021443Z/raw_a3b_layer1_4096.pt"
data=torch.load(TRACE,map_location="cpu",weights_only=False);T,H,D=data["q"].shape
assert (T,H,D)==(4096,32,128)
joined=torch.cat([data[name].reshape(T,H*D) for name in ("q","k","v")],dim=1)
q,k,v=(joined.narrow(1,part*H*D,H*D).view(T,H,D) for part in range(3))
raw=data["raw_gate"].reshape(T,H,D).float();bias=data["dt_bias"].reshape(1,H,D).float()
factor=data["A_log"].reshape(1,H,1).float().exp()
gate=(-torch.nn.functional.softplus(raw+bias)*factor).contiguous()
beta=data["raw_beta"].float().sigmoid().contiguous();initial=data["initial_state"].clone()
state=initial.clone();indices=data["idx"].to(torch.int32).contiguous();cu=data["cu"].to(torch.int32).contiguous()
CONFIGS={"A1":(1,1),"W1":(1,2),"W2":(2,2),"W4":(4,2),"W8":(8,2),"W16":(16,2)}
rng=random.Random(args.seed);checks=[];windows=[];profiles=[]
for length in (33,255,257,4096):
    bounds=torch.tensor([0,length],dtype=torch.int32)
    refstate=initial.clone()
    reference,_=op.prefill(q[:length],k[:length],v[:length],gate[:length],beta[:length],refstate,indices,bounds,32,2,1,0,1,0,True)
    for arm,(W,mode) in CONFIGS.items():
        ss=initial.clone()
        oo,_=op.prefill(q[:length],k[:length],v[:length],gate[:length],beta[:length],ss,indices,bounds,32,2,W,0,mode,0,True)
        assert torch.equal(oo.view(torch.int16),reference.view(torch.int16)) and torch.equal(ss.view(torch.int32),refstate.view(torch.int32)),(arm,length)
        checks.append({"length":length,"arm":arm,"output_bitwise":True,"state_bitwise":True})
def measure(arm,idle=False,profile=False):
    state.copy_(initial)
    if idle:time.sleep(.020)
    W,mode=CONFIGS[arm]
    fn=op.profile_prefill if profile else op.prefill
    c0=time.process_time_ns();t0=time.perf_counter_ns()
    result=fn(q,k,v,gate,beta,state,indices,cu,32,2,W,0,mode,0,True)
    row={"wall_ms":(time.perf_counter_ns()-t0)/1e6,"cpu_ms":(time.process_time_ns()-c0)/1e6}
    if profile:
        workers=result[2].tolist()
        assert sorted(int(x[0]) for x in workers)==sorted(cpus) and all(x[8]==1 for x in workers)
        row["workers"]=workers
    del result
    return row
for arm in CONFIGS:
    for _ in range(3):measure(arm)
growth_before=op.scratch_growth_count()
for condition in ("warm","idle20"):
    for step in range(8):
        order=list(CONFIGS);rng.shuffle(order)
        for arm in order:
            samples=[measure(label,condition=="idle20") for label in ("A1",arm,"A1")]
            baseline=(samples[0]["wall_ms"]+samples[2]["wall_ms"])/2
            candidate=samples[1]["wall_ms"]
            windows.append({"condition":condition,"step":step,"arm":arm,"samples":samples,
                "baseline_ms":baseline,"candidate_ms":candidate,"speedup":baseline/candidate,
                "aa":abs(samples[0]["wall_ms"]-samples[2]["wall_ms"])/baseline})
    print("WINDOW_CONDITION_DONE",args.seed,condition,flush=True)
growth_after=op.scratch_growth_count();assert growth_before==growth_after
for step in range(2):
    for arm in rng.sample(list(CONFIGS),len(CONFIGS)):
        row=measure(arm,False,True);row.update(step=step,arm=arm);profiles.append(row)
summary={}
for condition in ("warm","idle20"):
    summary[condition]={}
    for arm in CONFIGS:
        rr=[x for x in windows if x["condition"]==condition and x["arm"]==arm]
        summary[condition][arm]={"ms":statistics.median(x["candidate_ms"] for x in rr),
            "speedup_gm":math.exp(statistics.mean(math.log(x["speedup"]) for x in rr)),
            "aa_max":max(x["aa"] for x in rr),"aa_median":statistics.median(x["aa"] for x in rr),"n":len(rr)}
result={"scope":"4096-token captured A3B layer1 corrected-core replay; not actual serving",
 "utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"seed":args.seed,"cpus":cpus,"binding":binding,
 "configs":CONFIGS,"summary":summary,"windows":windows,"profiles":profiles,
 "profile_columns":["cpu","domain","team","rank","prep_ms","consume_ms","wait_ms","loop_ms","affinity_count",
 "thread_cpu_ms","prep_cpu_ms","consume_cpu_ms","wait_cpu_ms","prep_calls","consume_calls","prepared_bytes"],
 "validations":checks,"steady_scratch_growths":growth_after-growth_before,
 "trace_sha256":hashlib.sha256(TRACE.read_bytes()).hexdigest(),"binary_sha256":hashlib.sha256((B/"kda_head_reuse_20261202.so").read_bytes()).hexdigest(),
 "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "qkv_strides":[list(x.stride()) for x in (q,k,v)]}
dest=ROOT/"reports/kda_system/consumption_size_study_20261202";dest.mkdir(parents=True,exist_ok=True)
(dest/f"windows_seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
pool.deactivate()
print("WINDOWS_COMPLETE",args.seed,json.dumps(summary),flush=True)
