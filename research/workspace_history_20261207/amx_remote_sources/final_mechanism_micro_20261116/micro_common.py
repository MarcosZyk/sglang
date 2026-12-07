"""Deletion controls on the final AMX/C32 implementation; all ordinary support fixed."""
from pathlib import Path
import os,sys,json,random,statistics,datetime,hashlib,time,resource,math
R=Path("/workspace");assert Path("/.dockerenv").exists()
S=R/"research/kda_system/final_mechanism_micro_20261116"
O=R/"reports/kda_system/final_mechanism_micro_20261116"
sys.path.insert(0,str(R/"research/kda_system/tuned_amx_breakdown_20261116"))
import common_breakdown as old
PARAMS=old.PARAMS
CASES=[x for x in old.CASES if x["name"] in ["M_B1","L_B1"]]
ARMS=[{"name":"full","variant":13,"disabled":"None","phase_indices":[7],"target":"selected final design"},
      {"name":"without_row_residency","variant":12,"disabled":"current correction row in registers","phase_indices":[7],"target":"triangular solve"},
      {"name":"without_coefficient_reuse","variant":9,"disabled":"query/key/decay vector reuse","phase_indices":[6],"target":"causal coefficients"},
      {"name":"without_direct_BF16","variant":5,"disabled":"direct incoming BF16 production","phase_indices":[3,4],"target":"incoming production + packing"}]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):old.write(p,v)
def setup(cores):return old.setup(cores)
def reset(w):old.reset(w)
def op(torch,w,variant,profile=False):
    mod=torch.ops.kda_cache_profile if profile else torch.ops.kda_cache
    args=(*w["x"],w["state"],w["idx"],w["cu"])
    return lambda _:mod.reference(*args,32,7,31+32*variant)
def check(torch,w,variant):
    reset(w);r=op(torch,w,13)(0);ro=r[0].clone();rs=w["state"].clone();del r
    reset(w);r=op(torch,w,variant)(0)
    cross={"output":old.err(torch,r[0],ro),"state":old.err(torch,w["state"],rs)}
    assert all(x["finite"] and x["normalized_rms"]<.02 for x in cross.values()),(variant,cross)
    ro=r[0].clone();rs=w["state"].clone();assert r[1].data_ptr()==w["state"].data_ptr();del r
    reset(w);r=op(torch,w,variant,True)(0)
    observer={"output":old.err(torch,r[0],ro),"state":old.err(torch,w["state"],rs)}
    assert all(x["bitwise"] for x in observer.values()),(variant,observer)
    assert r[1].data_ptr()==w["state"].data_ptr()
    live=set(n for n in w["idx"].tolist() if n>=0);untouched=[n for n in range(w["state"].shape[0]) if n not in live]
    assert torch.equal(w["state"][untouched],w["initial"][untouched])
    for n,slot in enumerate(w["idx"].tolist()):
        if slot<0:assert not bool(r[0][int(w["cu"][n]):int(w["cu"][n+1])].count_nonzero())
    return {"variant":variant,"cross_to_full":cross,"observer":observer,"aliased_state":True,"untouched_slots":True}
def measure(torch,w,plan,rng):
    calls={};groups={}
    for arm in plan["arms"]:
        n=arm["name"];groups[n]=[n+"_A",n+"_B",n+"_profile"]
        for suffix in ["A","B","profile"]:calls[n+"_"+suffix]=op(torch,w,arm["variant"],suffix=="profile")
    for call in calls.values():
        for _ in range(2):reset(w);r=call(0);del r
    data={n:[] for n in calls};orders=[]
    for window in range(plan["windows"]):
        local={n:[] for n in calls};win_order=[]
        for trial in range(plan["trials"]):
            order=list(groups);rng.shuffle(order);trial_order=[]
            for name in order:
                labels=groups[name];pair=labels[:2].copy()
                if (window+trial)%2:pair.reverse()
                seq=[labels[2]]+pair if (window+trial//2)%2 else pair+[labels[2]]
                trial_order.append(seq)
                for label in seq:local[label].append(old.one_sample(torch,w,"amx",calls[label],label.endswith("_profile")))
            win_order.append(trial_order)
        orders.append(win_order)
        for name,samples in local.items():data[name].append({"median_ms":statistics.median(x["ms"] for x in samples),"samples":samples})
    variants={n:{"median_ms":statistics.median(x["median_ms"] for x in wins),"windows":wins} for n,wins in data.items()}
    AA={};overhead={}
    for n,labels in groups.items():
        a,b=(variants[k]["median_ms"] for k in labels[:2]);dev=max(a/b,b/a)-1
        AA[n]={"pass":dev<=plan["AA_limit"],"deviation":dev,"limit":plan["AA_limit"]}
        ratio=variants[labels[2]]["median_ms"]/statistics.median([a,b])
        overhead[n]={"profile_to_numeric_ratio":ratio,"within_diagnostic_limit":abs(ratio-1)<=plan["observer_relative_limit"]}
    return {"variants":variants,"orders":orders,"AA":AA,"observer_overhead":overhead,"all_AA_pass":all(x["pass"] for x in AA.values())}
