"""Matched final-reference/redesign clocks; phase observers keep exact arithmetic."""
from pathlib import Path
import sys,os,json,hashlib,datetime,statistics,math,random,time,resource
R=Path("/workspace")
assert Path("/.dockerenv").exists()
S=R/"research/kda_system/tuned_amx_breakdown_20261116"
O=R/"reports/kda_system/tuned_amx_breakdown_20261116"
sys.path.insert(0,str(R/"research/kda_system/gpu_parameter_tuning_20261112"))
import padded_common as base
CASES=base.CASES
PARAMS={"chunk":64,"state_tile":64,"output_tile":128,"dot_n":64,"inverse_padding":16}
GPU_PHASES=["Q normalization","K normalization","gate prefix","diagonal coefficients",
            "inter coefficients + full inverse","U/Z recomputation","state + snapshots","readout"]
AMX_PHASES=["scratch setup","chunk initialization","normalization + gates","incoming BF16 production",
            "incoming state packing","shared incoming GEMM","causal coefficients","direct triangular solve",
            "local readout packing + GEMM","output emission","outgoing production + packing","state decay","outgoing GEMM"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(v,indent=2)+"\n");t.replace(p)
def setup(cores):
    torch,trace,env,cpus=base.setup(cores)
    selected=json.loads((R/"reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json").read_text())
    assert selected["parameters"]==PARAMS
    assert env["padded_binary"]["sha256"]==selected["binary_sha256"]
    build_path=R/"reports/kda_system/cache_tuning_20261111/BUILD_kda_cache_profile.json"
    b=json.loads(build_path.read_text());assert b["complete"]
    for f,h in b["hashes"].items():assert sha(R/f)==h,f
    lib=R/b["binaries"]["kda_cache_profile"];torch.ops.load_library(str(lib))
    env["AMX_observer"]={"path":str(lib.relative_to(R)),"sha256":sha(lib),"build_receipt_sha256":sha(build_path)}
    env["measurement_boundary"]="One returned complete KDA call; output disposal, reset, warmup, profile extraction outside the clock."
    torch.manual_seed(20261116)
    return torch,trace,env,cpus
def amx_policy(torch,w):
    positive=[n for n,slot in zip(w["lengths"],w["idx"].tolist()) if n>0 and slot>=0]
    return "balanced" if positive and len(positive)*w["H"]>torch.get_num_threads() and max(positive)>=2*min(positive) else "reference"
def call(torch,w,design,profile=False,chunk=32):
    if design=="gpu":return base.call(torch,w,"gpu_tuned",PARAMS,profile=profile)
    module=torch.ops.kda_cache_profile if profile else torch.ops.kda_cache
    op=getattr(module,amx_policy(torch,w));args=(*w["x"],w["state"],w["idx"],w["cu"])
    return lambda _:op(*args,chunk,7,447)
def reset(w):base.reset(w)
def err(torch,a,b):return base.error(torch,a,b)
def validate_observer(torch,w,design,chunk=32):
    reset(w);a=call(torch,w,design,False,chunk)(0)
    ao=a[0].clone();ast=w["state"].clone();alias_a=a[1].data_ptr()==w["state"].data_ptr();del a
    reset(w);b=call(torch,w,design,True,chunk)(0)
    alias_b=b[1].data_ptr()==w["state"].data_ptr()
    output=err(torch,b[0],ao);state=err(torch,w["state"],ast)
    assert output["bitwise"] and state["bitwise"] and alias_a and alias_b,(design,chunk,output,state)
    slots=set(x for x in w["idx"].tolist() if x>=0)
    unused=[x for x in range(w["state"].shape[0]) if x not in slots]
    assert torch.equal(w["state"][unused],w["initial"][unused])
    for n,slot in enumerate(w["idx"].tolist()):
        if slot<0:assert not bool(b[0][int(w["cu"][n]):int(w["cu"][n+1])].count_nonzero())
    return {"design":design,"chunk":PARAMS["chunk"] if design=="gpu" else chunk,
            "output":output,"state":state,"aliased_state":alias_a and alias_b,"unused_slots_preserved":True}
def profile_data(torch,design,result,wall):
    if design=="gpu":
        phases=[float(x)*1000 for x in result[2].tolist()]
        other=wall-sum(phases)
        assert len(phases)==8 and other>=-.005,(wall,phases)
        return {"phase_ms":phases,"call_other_ms":other,"phase_sum_ms":sum(phases),
                "boundary":"Sequential global stage wall clocks; remaining call includes output preparation and return."}
    rows=torch.ops.kda_cache_profile.get_profile().tolist()
    active=[x for x in rows if x[5]>0];assert active
    critical=max(active,key=lambda x:x[4]+x[5])
    phases=[x*1000 for x in critical[10:]]
    worker=critical[5]*1000;start=critical[4]*1000
    other=wall-sum(phases);assert other>=-.005,(wall,phases,critical)
    return {"phase_ms":phases,"call_other_ms":other,"phase_sum_ms":sum(phases),
            "critical_worker":critical,"workers":active,
            "critical_start_ms":start,"critical_wall_ms":worker,
            "critical_worker_unattributed_ms":worker-sum(phases),
            "outside_critical_interval_ms":wall-start-worker,
            "critical_off_cpu_ms":max(0.,(critical[5]-critical[6])*1000),
            "worker_cpu_sum_ms":sum(x[6] for x in active)*1000,
            "phase_worker_sums_ms":[sum(x[10+i] for x in active)*1000 for i in range(13)],
            "boundary":"One latest-finishing owner's full phase vector. Other=whole call minus that vector; never sums maxima from different workers."}
def one_sample(torch,w,design,op,profile):
    reset(w);r=op(0);del r
    reset(w)
    before=resource.getrusage(resource.RUSAGE_SELF);c0=time.thread_time_ns();t0=time.perf_counter_ns()
    r=op(0)
    t1=time.perf_counter_ns();c1=time.thread_time_ns();after=resource.getrusage(resource.RUSAGE_SELF)
    d={"ms":(t1-t0)/1e6,"caller_cpu_ms":(c1-c0)/1e6,
       "process_cpu_ms":1000*((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime)),
       "minor_faults":after.ru_minflt-before.ru_minflt,
       "voluntary_switches":after.ru_nvcsw-before.ru_nvcsw,
       "involuntary_switches":after.ru_nivcsw-before.ru_nivcsw}
    if profile:d["profile"]=profile_data(torch,design,r,d["ms"])
    del r
    return d
def measure(torch,w,plan,rng,bridge=False):
    specs={"gpu_A":("gpu",False,64),"gpu_B":("gpu",False,64),"gpu_profile":("gpu",True,64),
           "amx_A":("amx",False,32),"amx_B":("amx",False,32),"amx_profile":("amx",True,32)}
    groups={"gpu":["gpu_A","gpu_B","gpu_profile"],"amx":["amx_A","amx_B","amx_profile"]}
    if bridge:
        specs.update({"amx_C64_A":("amx",False,64),"amx_C64_B":("amx",False,64),"amx_C64_profile":("amx",True,64)})
        groups["amx_C64"]=["amx_C64_A","amx_C64_B","amx_C64_profile"]
    ops={n:call(torch,w,d,p,c) for n,(d,p,c) in specs.items()}
    for op in ops.values():
        for _ in range(2):reset(w);r=op(0);del r
    data={n:[] for n in ops};orders=[]
    for window in range(plan["windows"]):
        local={n:[] for n in ops};window_order=[]
        for trial in range(plan["trials"]):
            group_order=list(groups);rng.shuffle(group_order);trial_order=[]
            for g in group_order:
                labels=groups[g];numerics=labels[:2].copy()
                if (trial+window)%2:numerics.reverse()
                order=([labels[2]]+numerics) if (trial//2+window)%2 else (numerics+[labels[2]])
                trial_order.append(order)
                for name in order:
                    design,profile,_=specs[name]
                    local[name].append(one_sample(torch,w,design,ops[name],profile))
            window_order.append(trial_order)
        orders.append(window_order)
        for name,samples in local.items():
            data[name].append({"median_ms":statistics.median(x["ms"] for x in samples),"samples":samples})
    variants={n:{"median_ms":statistics.median(x["median_ms"] for x in wins),"windows":wins} for n,wins in data.items()}
    aa={};overhead={}
    for g,labels in groups.items():
        a,b=(variants[n]["median_ms"] for n in labels[:2]);dev=max(a/b,b/a)-1.
        aa[g]={"pass":dev<=plan["AA_limit"],"deviation":dev,"limit":plan["AA_limit"]}
        ratio=variants[labels[2]]["median_ms"]/statistics.median([a,b])
        overhead[g]={"profile_to_numeric_ratio":ratio,
                     "within_diagnostic_limit":abs(ratio-1)<=plan["observer_relative_limit"]}
    return {"variants":variants,"orders":orders,"AA":aa,"observer_overhead":overhead,
            "all_AA_pass":all(x["pass"] for x in aa.values())}
