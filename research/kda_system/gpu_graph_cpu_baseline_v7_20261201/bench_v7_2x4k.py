"""A3B 2x4K V6/V7 core A/B with embedded normalization clocks."""
from pathlib import Path
import argparse,datetime,fcntl,hashlib,importlib.util,json,random,statistics,sys,time

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
TRACE=ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
LOCK=ROOT/"reports/servegen_evaluation/.pipeline.lock"
parser=argparse.ArgumentParser()
parser.add_argument("--rep",type=int,required=True)
parser.add_argument("--out",type=Path,required=True)
args=parser.parse_args()
assert args.out.is_relative_to(ROOT/"reports/kda_system/gpu_graph_cpu_baseline_v7_20261201")
args.out.mkdir(parents=True,exist_ok=True)
dest=args.out/f"v7_2x4k_rep{args.rep}.json"
assert not dest.exists()
sha=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
def save(x):
    tmp=dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(x,indent=2)+"\n")
    tmp.replace(dest)
with LOCK.open("a+") as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path.insert(0,str(ROOT/"research/kda_system"))
    from balanced_affinity import configure,verify
    cpus=configure(64)
    import torch
    torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
    so={
        "v6":ROOT/".cache/torch_extensions/kda_gpu_port_v6_20261130/kda_gpu_port_v6_20261130.so",
        "v7":ROOT/".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
        "pool":ROOT/".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so",
    }
    torch.ops.load_library(str(so["v6"]));torch.ops.load_library(str(so["v7"]))
    raw=torch.load(TRACE,weights_only=True)
    q,k,v=(raw[x].contiguous() for x in ("q","k","v"))
    g=raw["g"].float().contiguous();beta=raw["beta"].float().contiguous()
    assert q.shape==(4096,32,128) and k.shape==v.shape==g.shape==q.shape
    prefix=g.view(64,64,32,128).cumsum(1).view_as(g).contiguous()
    state=torch.zeros((1,32,128,128),dtype=torch.float32)
    idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,4096],dtype=torch.int32)
    ops={"v6":torch.ops.kda_gpu_port_v6.core_prefill_prefix,
         "v7":torch.ops.kda_gpu_port_v7.core_prefill_prefix}
    def reset():state.zero_()
    def twice(arm,profile=False):
        phases=[]
        for _ in range(2):
            out,_,stats=ops[arm](q,k,v,prefix,beta,state,idx,cu,64,True,False,profile)
            if profile:
                phases.append([float(x)*1000 for x in stats.tolist()])
            del out
        return phases
    rec=dict(complete=False,rep=args.rep,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             source_sha256=sha(__file__),trace_sha256=sha(TRACE),
             binaries_sha256={k:sha(v) for k,v in so.items()},
             affinity=verify(64,cpus),windows=[],profile_windows=[])
    spec=importlib.util.spec_from_file_location("cpu_activation_pool_20261129",so["pool"])
    pool=importlib.util.module_from_spec(spec);spec.loader.exec_module(pool)
    assert pool.install(1<<20,512<<20)
    pool.reserve(q.numel()*q.element_size(),4);pool.activate()
    rec["pool_before"]=dict(pool.stats());save(rec)
    rng=random.Random(20261201+args.rep)
    for window in range(11):
        order=["v6_A","v7_A","v6_B","v7_B"];rng.shuffle(order)
        samples={}
        for label in order:
            arm=label[:2]
            for _ in range(2):reset();twice(arm)
            miss=pool.stats()["misses"];times=[]
            for _ in range(3):
                reset();start=time.perf_counter_ns();twice(arm)
                times.append((time.perf_counter_ns()-start)/1e6)
            assert pool.stats()["misses"]==miss
            samples[label]=dict(times_ms=times,median_ms=statistics.median(times))
        rec["windows"].append(dict(index=window,order=order,samples=samples));save(rec)
        print("V7_WINDOW",args.rep,window,round(samples["v6_A"]["median_ms"],3),
              round(samples["v7_A"]["median_ms"],3),flush=True)
    for window in range(7):
        order=["v6","v7"];rng.shuffle(order);arms={}
        for arm in order:
            for _ in range(2):reset();twice(arm,True)
            reset();start=time.perf_counter_ns();phases=twice(arm,True)
            arms[arm]=dict(envelope_ms=(time.perf_counter_ns()-start)/1e6,
                           q_norm_ms=sum(x[0] for x in phases),
                           k_norm_ms=sum(x[1] for x in phases))
        rec["profile_windows"].append(dict(index=window,order=order,arms=arms));save(rec)
    rec["pool_after"]=dict(pool.stats());pool.deactivate()
    rec["last_affinity"]=verify(64,cpus)
    rec["complete"]=True
    rec["finished_utc"]=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save(rec)
    print("V7_COMPLETE",args.rep,flush=True)
