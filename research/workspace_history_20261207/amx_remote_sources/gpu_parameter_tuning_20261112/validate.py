"""Numerical and dataflow-preservation checks before any timing."""
from common import *
torch,trace,env,cpus=setup(32)
torch.manual_seed(20261112)
checks=[]
def oracle(w):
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
for C in [16,32,64]:
    for lengths in [[0],[1],[17],[65],[129],[0,17,65]]:
        w=workload(torch,trace,lengths,heads=2,nonzero=True,strided=True,invalid=len(lengths)>1)
        reset(w);old,os_=torch.ops.kda_gpu_port_v5.core(*w["x"],w["state"],w["idx"],w["cu"],C,True,True)
        old=old.clone();old_state=w["state"].clone()
        p=dict(DEFAULT,chunk=C);reset(w);new=call(torch,w,"gpu_tuned",p)(0)[0]
        assert torch.equal(new,old) and torch.equal(w["state"],old_state),(C,lengths)
        checks.append({"kind":"source_copy_defaults_bitwise","chunk":C,"lengths":lengths})
w=workload(torch,trace,[17,65],heads=2,nonzero=True,strided=True)
eo,es=oracle(w)
for p in grid():
    reset(w);out,ret=call(torch,w,"gpu_tuned",p)(0)
    oe,se=error(torch,out,eo),error(torch,w["state"],es)
    assert oe["finite"] and se["finite"] and oe["normalized_rms"]<.02 and se["normalized_rms"]<.02,(p,oe,se)
    assert ret.data_ptr()==w["state"].data_ptr()
    assert torch.equal(w["state"][2:],w["initial"][2:])
    checks.append({"kind":"parameter_grid_FP64_recurrence","parameters":p,"output":oe,"state":se})
for C in [16,32,64,128]:
    w=workload(torch,trace,[1286],heads=32,nonzero=True)
    ps=[dict(DEFAULT,chunk=C),dict(DEFAULT,chunk=C,state_tile=128,output_tile=128,dot_n=16)]
    calls={"reference":call(torch,w,"gpu_default")}
    calls.update({key(p):call(torch,w,"gpu_tuned",p) for p in ps})
    checks.append({"kind":"trained_large_grid","chunk":C,"result":check_calls(torch,w,calls)})
w=workload(torch,trace,[17,65],heads=2,nonzero=True)
p=dict(DEFAULT,chunk=128,state_tile=64,output_tile=128,dot_n=32)
reset(w);plain=call(torch,w,"gpu_tuned",p)(0)[0].clone();plain_state=w["state"].clone()
reset(w);out,ret,stats=call(torch,w,"gpu_tuned",p,profile=True)(0)
assert torch.equal(plain,out) and torch.equal(plain_state,w["state"]) and stats.numel()==8
checks.append({"kind":"profile_preserves_math_and_stages"})
for field,value in [("chunk",8),("state_tile",17),("output_tile",16),("dot_n",128)]:
    reset(w);p=dict(DEFAULT);p[field]=value
    try:call(torch,w,"gpu_tuned",p)(0)
    except RuntimeError:pass
    else:raise AssertionError((field,value))
    assert torch.equal(w["state"],w["initial"])
    checks.append({"kind":"invalid_parameter_rejected_before_state_write","field":field})
from balanced_affinity import verify
record={"complete":True,"utc":utc(),"environment":env,"last_affinity":verify(32,cpus),
        "checks":checks,"count":len(checks),"parameter_grid_size":len(grid()),
        "maximum_grid_normalized_rms":max(c[side]["normalized_rms"] for c in checks if c["kind"]=="parameter_grid_FP64_recurrence" for side in ["output","state"]),
        "scope":"Untimed validation. FP64 token recurrence independent of chunk inverse/packing; default parameters match frozen port bitwise."}
assert not (O/"VALIDATION.json").exists()
write(O/"VALIDATION.json",record)
print("PARAMETER PREFLIGHT PASSED",record["count"],"checks; max RMS",record["maximum_grid_normalized_rms"],flush=True)
