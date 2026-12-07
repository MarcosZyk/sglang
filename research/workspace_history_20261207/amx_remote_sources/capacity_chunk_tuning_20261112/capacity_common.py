"""Capacity-derived geometry, shared correctness and fair KDA timing support."""
from pathlib import Path
import sys,math
ROOT=Path("/workspace")
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_parameter_tuning_20261112"))
import padded_common as previous
from padded_common import *
R=ROOT;S=R/"research/kda_system/capacity_chunk_tuning_20261112";O=R/"reports/kda_system/capacity_chunk_tuning_20261112"
ANCHOR=json.loads((R/"reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json").read_text())["parameters"]
PHASES=["Q normalization","K normalization","prefix","diagonal coefficients","inter-coefficients + inverse","recompute","state + snapshots","readout"]
def setup(cores,observer=True):
    torch,trace,env,cpus=previous.setup(cores)
    for name in ["kda_gpu_capacity"]+(["kda_gpu_capacity_profile"] if observer else []):
        b=json.loads((O/(name+"_BUILD.json")).read_text());assert b["complete"]
        for f,h in b["hashes"].items():assert sha(R/f)==h,f
        torch.ops.load_library(str(R/b["binary"]))
        env[name]={"path":b["binary"],"sha256":sha(R/b["binary"])}
    return torch,trace,env,cpus
def call(torch,w,p,profile=False):
    op=torch.ops.kda_gpu_capacity_profile if profile else torch.ops.kda_gpu_capacity
    args=(*w["x"],w["state"],w["idx"],w["cu"])
    extra=(p["state_tile"],p["output_tile"],p["dot_n"],p["inverse_padding"])
    if profile:return lambda _:op.forward(*args,p["chunk"],True,True,True,*extra)
    return lambda _:op.core(*args,p["chunk"],True,True,*extra)
def align16(x):return 16*math.ceil(x/16)
def counts(lengths,H,P,p):
    C=p["chunk"];B=len(lengths);T=sum(lengths);nc=sum(math.ceil(L/C) for L in lengths);small=nc*H<=256
    jobs={"Q normalization":T*H,"K normalization":T*H,"prefix":nc*H,
          "diagonal coefficients":0 if small else nc*H*C,"inter-coefficients + inverse":nc*H,
          "recompute":0 if small else nc*H,"state + snapshots":B*H*(128//p["state_tile"]),
          "readout":nc*H*(128//p["output_tile"])}
    return {"chunks":nc,"heads":H,"cores":P,"owners":B*H,"small_grid":small,"jobs":jobs,
            "waves":{k:math.ceil(v/P) if v else 0 for k,v in jobs.items()},
            "prep_jobs_per_core":nc*H/P,"tail_efficiency":T/(nc*C) if nc else 1,
            "snapshot_logical_bytes":4*nc*H*128*128}
def chunk_for_jobs(lengths,H,P,multiplier):
    top=align16(max(lengths))
    def score(C):
        jobs=sum(math.ceil(L/C) for L in lengths)*H;target=P*multiplier
        return (abs(jobs-target),0 if jobs>=target else 1,C)
    return min(range(16,top+1,16),key=score)
def state_for_jobs(B,H,P):
    return min([16,32,64,128],key=lambda v:(abs(B*H*(128//v)-P),0 if B*H*(128//v)>=P else 1,-v))
def local_capacity(C,p):
    # Phase-local active-data approximations, not simultaneous allocation sums.
    pad=p["inverse_padding"];D=128;N=p["dot_n"]
    fixed=42*1024
    inverse=8*C*(C+pad)+fixed
    recompute=6*C*C+(4*pad+12*D+4*N)*C+fixed
    state=6*p["state_tile"]*D+6*C*p["state_tile"]+max(2*D*min(N,p["state_tile"]),2*C*N)
    return {"inverse_active_estimate":inverse,"recompute_active_estimate":recompute,"state_arrays_and_pack":state,
            "inverse_L_M_allocation":8*C*(C+pad),
            "interpretation":"Approximate phase-local active arrays. Library scratch and exact cache-line reuse are additional constraints; estimates are tested with elapsed-time interventions."}
def cache_bound(l2_bytes,p):
    return max(C for C in range(16,8193,16) if max(local_capacity(C,p)[k] for k in ["inverse_active_estimate","recompute_active_estimate"])<=l2_bytes)
def memory_bound(lengths,H,P,p,observer=False):
    C=p["chunk"];B=len(lengths);T=sum(lengths);nc=sum(math.ceil(L/C) for L in lengths)
    global_work=4*T*H*128+12*nc*H*C*128+4*nc*H*C*C+4*nc*H*C*16+2*nc*H*128*128
    inverse_worker=8*C*(C+p["inverse_padding"])+2*C*C+12*C*128+4*C*p["dot_n"]+256*1024
    active=min(P,nc*H)
    return int(global_work+active*inverse_worker+4*(B+3)*H*128*128+2*T*H*128+(global_work if observer else 0))
def model_cases(l2_bytes):
    cases=[{"name":"S_H32_P64","cores":64,"heads":32,"lengths":[326]},
           {"name":"M_H32_P64","cores":64,"heads":32,"lengths":[1286]},
           {"name":"L_H32_P64","cores":64,"heads":32,"lengths":[6843]},
           {"name":"M_H8_P64","cores":64,"heads":8,"lengths":[1286]}]
    cases += [{"name":f"M_H32_P{P}","cores":P,"heads":32,"lengths":[1286]} for P in [32,48,80,96]]
    cases += [{"name":"M_B4_H32_P64","cores":64,"heads":32,"lengths":[1286]*4}]
    bound=cache_bound(l2_bytes,ANCHOR)
    for case in cases:
        variants={}
        def add(label,C,vs=None):
            p=dict(ANCHOR,chunk=C)
            if vs is not None:p["state_tile"]=vs
            key=tuple(p.values())
            if key in variants:variants[key]["labels"].append(label);return
            variants[key]={"id":f'C{C}_S{p["state_tile"]}',"labels":[label],"parameters":p,
                           "counts":counts(case["lengths"],case["heads"],case["cores"],p),"local_capacity":local_capacity(C,p),
                           "peak_memory_bound":memory_bound(case["lengths"],case["heads"],case["cores"],p,True)}
        add("fixed_C64",64)
        for mult in ([.5,1,2,4] if case["name"]=="S_H32_P64" else [1,2,4]):
            C=chunk_for_jobs(case["lengths"],case["heads"],case["cores"],mult);add(f"target_{mult:g}P",C)
        if max(case["lengths"])>=bound:
            for C in [bound-16,bound,bound+16]:add("cache_boundary",C)
        C=chunk_for_jobs(case["lengths"],case["heads"],case["cores"],1)
        vs=state_for_jobs(len(case["lengths"]),case["heads"],case["cores"])
        add("target_P_and_state",C,vs)
        add("fixed_C64_and_state",64,vs)
        case["variants"]=list(variants.values())
    return cases,bound
def oracle(torch,w):
    q,k,v,g,beta=[x.double() for x in w["x"]]
    q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()/(q.shape[-1]**.5)
    k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt()
    state=w["initial"].double().clone();out=torch.zeros_like(v)
    for n,slot in enumerate(w["idx"].tolist()):
        if slot<0:continue
        z=state[slot]
        for t in range(int(w["cu"][n]),int(w["cu"][n+1])):
            z.mul_(g[t].exp()[:,None,:])
            prediction=torch.bmm(z,k[t].unsqueeze(-1)).squeeze(-1)
            delta=beta[t,:,None]*(v[t]-prediction)
            z.add_(delta[:,:,None]*k[t,:,None,:])
            out[t]=torch.bmm(z,q[t].unsqueeze(-1)).squeeze(-1)
    return out,state
