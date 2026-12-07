"""Fair fresh-state complete KDA clocks and frozen parameter grids."""
from pathlib import Path
import argparse,datetime,hashlib,itertools,json,math,os,random,resource,statistics,sys,time
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_parameter_tuning_20261112";O=R/"reports/kda_system/gpu_parameter_tuning_20261112"
TRACE=R/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"
CASES=[{"name":"S_B1","lengths":[326]},{"name":"M_B1","lengths":[1286]},
       {"name":"L_B1","lengths":[6843]},{"name":"M_B4_equal","lengths":[1286]*4},
       {"name":"M_B4_ragged","lengths":[326,624,1286,2908]}]
TRAIN=CASES[1:3]
DEFAULT={"chunk":64,"state_tile":32,"output_tile":64,"dot_n":64}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2)+"\n");tmp.replace(p)
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def grid():
    return [dict(zip(DEFAULT,values)) for values in itertools.product([16,32,64,128],[16,32,64,128],[32,64,128],[16,32,64])]
def key(p):return "C{chunk}_S{state_tile}_O{output_tile}_N{dot_n}".format(**p)
def setup(cores):
    assert not os.environ.get("LD_PRELOAD","")
    sys.path.insert(0,str(R/"research/kda_system"))
    from balanced_affinity import configure,verify
    cpus=configure(cores)
    import torch
    torch.set_num_threads(cores);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
    build=json.loads((O/"BUILD.json").read_text())
    for name,h in build["hashes"].items():assert sha(R/name)==h,name
    libs={"gpu_default":".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so",
          "gpu_tuned":build["binary"],"amx":".cache/torch_extensions/kda_cache_20261111/kda_cache.so"}
    for name in libs.values():torch.ops.load_library(str(R/name))
    assert sha(R/libs["amx"])=="e2e8ee20ca64c0fc09f5bd1015ecaaf4ec628524fbf61529f513427e4cc31bee"
    receipt={"cores":cores,"pid":os.getpid(),"affinity":verify(cores,cpus),"torch":torch.__version__,
             "trace_sha256":sha(TRACE),"binaries":{k:{"path":v,"sha256":sha(R/v)} for k,v in libs.items()},
             "omp_libraries":sorted(set(x.split()[-1] for x in Path("/proc/self/maps").read_text().splitlines() if "libgomp" in x or "libiomp" in x)),
             "utc":utc()}
    return torch,torch.load(TRACE,weights_only=True),receipt,cpus
def workload(torch,trace,lengths,heads=None,nonzero=False,strided=False,invalid=False):
    ix=torch.arange(sum(lengths))%trace["q"].shape[0]
    x=[trace[n][ix].contiguous() for n in ["q","k","v","g","beta"]]
    if heads:x=[a[:,torch.arange(heads)%a.shape[1]].contiguous() for a in x]
    if strided:x[:3]=[torch.stack([a,torch.zeros_like(a)],2)[:,:,0,:] for a in x[:3]]
    H=x[0].shape[1];B=len(lengths)
    initial=torch.randn(B+3,H,128,128)*.01 if nonzero else torch.zeros(B+3,H,128,128)
    idx=torch.arange(B,dtype=torch.int32)
    if invalid and B>1:idx[0]=-1
    cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
    return {"x":x,"initial":initial,"state":initial.clone(),"idx":idx,"cu":cu,"H":H,"lengths":lengths}
def reset(w):w["state"].copy_(w["initial"])
def call(torch,w,impl,p=None,profile=False,decode=False):
    args=(*w["x"],w["state"],w["idx"],w["cu"])
    if impl=="gpu_default":
        if profile:return lambda _:torch.ops.kda_gpu_port_v5.forward(*args,64,True,True,not decode)
        return lambda _:torch.ops.kda_gpu_port_v5.core(*args,64,True,not decode)
    if impl=="gpu_tuned":
        params=p or DEFAULT
        extra=(params["chunk"],True,not decode,params["state_tile"],params["output_tile"],params["dot_n"])
        if profile:return lambda _:torch.ops.kda_gpu_tuned.forward(*args,extra[0],True,True,not decode,*extra[3:])
        return lambda _:torch.ops.kda_gpu_tuned.core(*args,*extra)
    assert impl=="amx"
    positive=[L for L,slot in zip(w["lengths"],w["idx"].tolist()) if L>0 and slot>=0]
    balanced=positive and len(positive)*w["H"]>torch.get_num_threads() and max(positive)>=2*min(positive)
    op=torch.ops.kda_cache.balanced if balanced else torch.ops.kda_cache.reference
    return lambda _:op(*args,32,2 if decode else 7,447)
def error(torch,a,b):
    d=a.double()-b.double()
    return {"finite":bool(a.isfinite().all()),"bitwise":bool(torch.equal(a,b)),
            "max_abs":float(d.abs().max()) if d.numel() else 0.,
            "normalized_rms":float(d.square().mean().sqrt()/b.double().square().mean().sqrt().clamp_min(1e-12)) if d.numel() else 0.}
def check_calls(torch,w,calls):
    reset(w);first=next(iter(calls));ro=calls[first](0)[0].clone();rs=w["state"].clone();result={}
    for label,op in calls.items():
        reset(w);out=op(0)[0];oe,se=error(torch,out,ro),error(torch,w["state"],rs)
        assert oe["finite"] and se["finite"] and oe["normalized_rms"]<.02 and se["normalized_rms"]<.02,(label,oe,se)
        result[label]={"output":oe,"state":se}
    return result
def measure(calls,w,plan,rng,groups=None):
    if groups is None:groups={label:[label] for label in calls}
    collected={label:[] for label in calls};orders=[]
    for op in calls.values():
        for _ in range(2):reset(w);op(0)
    for window in range(plan["windows"]):
        data={label:[] for label in calls};window_order=[]
        for trial in range(plan["trials"]):
            group_names=list(groups);rng.shuffle(group_names);trial_order=[]
            for group in group_names:
                labels=list(groups[group])
                # Exactly balance replica ordering over even-numbered trial sets.
                if len(labels)==2:
                    if (trial+window)%2:labels.reverse()
                else:rng.shuffle(labels)
                trial_order.append(labels)
                for label in labels:
                    for _ in range(plan["warmups"]):reset(w);calls[label](0)
                    reset(w);before=resource.getrusage(resource.RUSAGE_SELF)
                    c0=time.thread_time_ns();t0=time.perf_counter_ns();calls[label](0)
                    t1=time.perf_counter_ns();c1=time.thread_time_ns();after=resource.getrusage(resource.RUSAGE_SELF)
                    data[label].append({"ms":(t1-t0)/1e6,"caller_cpu_ms":(c1-c0)/1e6,
                        "process_cpu_ms":1000*((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime)),
                        "minor_faults":after.ru_minflt-before.ru_minflt,
                        "voluntary_switches":after.ru_nvcsw-before.ru_nvcsw,
                        "involuntary_switches":after.ru_nivcsw-before.ru_nivcsw})
            window_order.append(trial_order)
        orders.append(window_order)
        for label,samples in data.items():collected[label].append({"median_ms":statistics.median(x["ms"] for x in samples),"samples":samples})
    variants={label:{"median_ms":statistics.median(x["median_ms"] for x in windows),"windows":windows} for label,windows in collected.items()}
    gates={}
    for name,labels in groups.items():
        if len(labels)!=2:continue
        a,b=(variants[x]["median_ms"] for x in labels);dev=max(a/b,b/a)-1.
        gates[name]={"pass":dev<=plan["AA_limit"],"deviation":dev,"limit":plan["AA_limit"]}
    return {"orders":orders,"variants":variants,"AA":gates,"all_AA_pass":all(x["pass"] for x in gates.values())}
def pair_median(row,prefix):
    return statistics.median(row["variants"][prefix+"_"+x]["median_ms"] for x in ["A","B"])
def profiles(torch,w,p,iterations=3):
    samples={}
    for impl in ["gpu_default","gpu_tuned"]:
        op=call(torch,w,impl,p,profile=True)
        for _ in range(2):reset(w);op(0)
        rows=[]
        for _ in range(iterations):
            reset(w);t0=time.perf_counter_ns();out=op(0);t1=time.perf_counter_ns()
            rows.append({"wall_ms":(t1-t0)/1e6,"phase_ms":[float(x)*1000 for x in out[2].tolist()]})
        samples[impl]=rows
    return {"phase_names":["Q normalization","K normalization","prefix","diagonal coefficients","inter-coefficients + inverse","recompute","state + snapshots","readout"],
            "samples":samples,"scope":"Observer-enabled eight-stage wall diagnosis, excluded from speedup clocks"}
