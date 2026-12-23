"""Untimed prefill graph arithmetic and physical worker audit; Docker only."""
from pathlib import Path
import argparse, hashlib, json, os, sys
assert Path("/.dockerenv").exists(), "Use Docker"
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P/"bench"))
p=argparse.ArgumentParser()
p.add_argument("--config",required=True);p.add_argument("--dest",required=True)
p.add_argument("--threads",type=int);p.add_argument("--child",action="store_true")
p.add_argument("--isolation-dir")
a=p.parse_args();cfg=json.loads(Path(a.config).read_text())
from cpu_plan import plan
placement=plan(cfg["cores"],cfg.get("worker_order","interleaved"))
workers=placement["worker_cpus"]
if a.threads:
    allowed=os.sched_getaffinity(0)
    workers=[c for c in workers if c in allowed][:a.threads]
    assert len(workers)==a.threads
if not a.child:
    from openmp_config import configure
    env=dict(os.environ);configure(env,workers,cfg.get("openmp_runtime","iomp"))
    env.update(OMP_NUM_THREADS=str(len(workers)),MKL_NUM_THREADS=str(len(workers)),
        OMP_THREAD_LIMIT=str(len(workers)),OMP_MAX_ACTIVE_LEVELS="1",OMP_WAIT_POLICY="ACTIVE",
        OPENBLAS_NUM_THREADS="1")
    os.execve(sys.executable,[sys.executable,*sys.argv,"--child"],env)
os.sched_setaffinity(0,set(workers))
import torch
torch.set_num_threads(len(workers));torch.set_num_interop_threads(1)
B=P/"build/native"
for name in ("kda_head_reuse_20261202","kda_state_io_cw_20261202","kda_budget_team_20261204",
             "kda_paper_gpu_v7_audit","kda_paper_balanced_20261207",
             "kda_short_conv_20261127","kda_short_conv_fused_v2_20261128","kda_cache_vecnorm"):
    directory=B/name
    if name=="kda_head_reuse_20261202":directory=B/cfg["prefill_binary_directory"]
    if name=="kda_paper_balanced_20261207":directory=B/cfg["graph_binary_directory"]
    torch.ops.load_library(str(directory/(name+".so")))
from openmp_config import pin
pin(workers,B)
torch.ops.load_library(str(B/cfg.get("float_env_binary_directory","kda_float_env")/"kda_float_env.so"))
torch.ops.kda_float_env.set(True)
if cfg.get("llama_prefill"):
    torch.ops.load_library(str(B/"llama_cpp/stack/kda_llama_stack.so"))
graph=torch.ops.kda_paper_balanced_20261207;op=torch.ops.kda_prefill_ablation
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
capture=P/"inputs/fixtures/prefill_full_l4096.pt"
outer=torch.load(capture,weights_only=False)["args"]
T=513;values=list(outer)
values[:4]=[x[:T] for x in values[:4]]
values[13]=torch.tensor([0,T],dtype=outer[13].dtype)
values[14]=torch.zeros_like(outer[14])
graph.reserve_forward_workspace(torch.empty(1,dtype=torch.uint8),T,32)
def error(x,r):
    x=x.float();r=r.float();d=x-r
    return {"bitwise":torch.equal(x,r),"finite":bool(torch.isfinite(x).all()),
            "nrms":float(d.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-30))}
def call(variant):
    args=list(values)
    args[10]=values[10].clone();args[11]=values[11].clone()
    args[-2]=variant;args[-1]=False
    out,_=graph.forward(*args)
    return out.clone(),args[10].clone(),args[11].clone()
checks=[];full={}
with torch.inference_mode():
    for name,new,old in (("G",7,0),("N",8,4),("A",9,2),("V",10,3)):
        ref=call(old);got=call(new);full[name]=got
        errors=[error(x,y) for x,y in zip(got,ref)]
        assert all(e["finite"] and e["bitwise"] for e in errors),(name,errors)
        assert graph.cpp_clock()>0
        checks.append({"node":name,"comparison":"new graph vs legacy graph",
                       "output_conv_state_recurrent_state":errors})
    errors=[error(x,y) for x,y in zip(full["V"],full["A"])]
    assert all(e["finite"] and e["bitwise"] for e in errors),errors
    checks.append({"comparison":"A/V","errors":errors})
    for name in ("N","A","V"):
        errors=[error(x,y) for x,y in zip(full[name],full["G"])]
        assert all(e["finite"] and e["nrms"]<=0.02 for e in errors),(name,errors)
        checks.append({"comparison":name+"/G","errors":errors,"nrms_limit":0.02})
    if cfg.get("llama_prefill"):
        got=call(11)
        errors=[error(x,y) for x,y in zip(got,full["G"])]
        assert all(e["finite"] and e["nrms"]<=0.02 for e in errors),errors
        checks.append({"comparison":"L/G full operator, output/conv/state","errors":errors,"nrms_limit":0.02})
    mixed,raw_gate,raw_beta,_,weight,bias,alog,dtbias=values[:8]
    trans=mixed.T
    grain=1 if trans.stride(1)>mixed.shape[1] and T<=2048 else max(1,T//min(len(workers),64))
    bias=torch.empty(0,dtype=torch.float32) if bias is None else bias.float().contiguous()
    conv=values[10].clone();idx=values[12].int().contiguous();cu=values[13].int().contiguous()
    qkv=torch.ops.kda_short_conv_fused_v2.prefill(trans,weight.T.contiguous(),bias,
        conv,values[14].gt(0),idx,cu,grain).T
    q,k,v=[x.view(T,32,128) for x in qkv.split(32*128,dim=1)]
    gate=raw_gate.float().reshape(T,32,128);factor=alog.float().reshape(1,32,1).exp()
    gate.add_(dtbias.float().reshape(1,32,128))
    if __import__("math").isnan(values[15]):
        torch.ops.aten.softplus.out(gate,1,20,out=gate);factor.neg_();gate.mul_(factor)
    else:gate.mul_(factor).sigmoid_().mul_(values[15])
    beta=raw_beta.float().reshape(T,32).sigmoid_()
    out=torch.empty_like(q);audits={}
    for name,C,W,flags in (("N",64,1,4),("A",32,8,3),("V",32,8,3)):
        state=values[11].clone()
        fn=op.audit_value_out if name=="V" else op.audit_out
        rows=fn(q,k,v,gate,beta,state,idx,cu,out,C,W,flags).tolist()
        assert [r[0] for r in rows]==workers and all(r[1]==1 for r in rows)
        jobs=64 if name=="V" else 32
        assert sum(r[2] for r in rows)==jobs and sum(r[3] for r in rows)==jobs*((T+C-1)//C)
        assert all(r[10]==C and r[11]==flags for r in rows)
        if name=="V":
            owners=min(len(workers)//2,32)
            active=rows[:owners*2]
            assert all(r[12]==tid%owners and r[13]==tid//owners and r[14]==64 and r[15]==owners for tid,r in enumerate(active))
            assert all(active[h][0]//40==active[h+owners][0]//40 for h in range(owners))
            if len(workers)>64:assert all(r[2]==0 and r[12]==r[13]==-1 for r in rows[64:])
        audits[name]=rows
if a.isolation_dir:
    from isolation_watch import require_live
    require_live(a.isolation_dir)
receipt={"complete":True,"performance_samples":0,"model_loads":0,"core_budget":cfg["cores"],
    "actual_workers":len(workers),"tokens":T,"capture_sha256":sha(capture),"checks":checks,
    "audits":audits,"worker_cpus":workers,
    "binary_sha256":{name:sha(B/cfg[key]/(name+".so")) for key,name in
        (("prefill_binary_directory","kda_head_reuse_20261202"),("graph_binary_directory","kda_paper_balanced_20261207"))}}
Path(a.dest).write_text(json.dumps(receipt,indent=2)+"\n")
print("PREFILL_PAPER_VERIFY_COMPLETE",len(workers),len(checks),flush=True)
