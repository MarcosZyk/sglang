"""Original GGML adapter vs serving transplant, identical inputs/clocks; Docker only."""
from pathlib import Path
import argparse,hashlib,json,math,os,statistics,sys
assert Path("/.dockerenv").exists(),"Use Docker"
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P/"bench"))
a=argparse.ArgumentParser()
a.add_argument("--config",required=True);a.add_argument("--dest",required=True)
a.add_argument("--isolation-dir",required=True);a.add_argument("--child",action="store_true")
args=a.parse_args();cfg=json.loads(Path(args.config).read_text())
from cpu_plan import plan
from openmp_config import configure,pin
workers=plan(cfg["cores"],cfg["worker_order"])["worker_cpus"]
if not args.child:
    env=dict(os.environ);configure(env,workers,cfg["openmp_runtime"])
    env.update(OMP_NUM_THREADS=str(len(workers)),MKL_NUM_THREADS=str(len(workers)),
        OMP_THREAD_LIMIT=str(len(workers)),OMP_MAX_ACTIVE_LEVELS="1",OMP_WAIT_POLICY="ACTIVE",
        OPENBLAS_NUM_THREADS="1",AMX_KDA_ENABLED="0",LD_PRELOAD="")
    os.execve(sys.executable,[sys.executable,*sys.argv,"--child"],env)
from isolation_watch import require_live
require_live(args.isolation_dir)
os.sched_setaffinity(0,set(workers))
import torch
torch.set_num_threads(len(workers));torch.set_num_interop_threads(1)
B=P/"build/native"
for name,directory in (("kda_llama_cpp",B/"llama_cpp/adapter"),
        ("kda_llama_stack",B/"llama_cpp/stack"),
        ("kda_short_conv_fused_v2_20261128",B/"kda_short_conv_fused_v2_20261128"),
        ("kda_head_reuse_20261202",B/cfg["prefill_binary_directory"])):
    torch.ops.load_library(str(directory/(name+".so")))
pin(workers,B)
torch.ops.load_library(str(B/cfg.get("float_env_binary_directory","kda_float_env")/"kda_float_env.so"))
torch.ops.kda_float_env.set(True)
original=torch.ops.kda_llama_cpp;new=torch.ops.kda_llama_stack
V=torch.ops.kda_prefill_ablation
def error(x,r):
    x=x.float();r=r.float()
    return {"bitwise":torch.equal(x,r),"finite":bool(torch.isfinite(x).all()),
        "nrms":float((x-r).square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-30))}
def reference(q,k,v,g,b,s0):
    q=q.float();k=k.float();v=v.float()
    q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(128)
    k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt()
    state=s0[0].clone();out=torch.empty_like(q)
    for t in range(len(q)):
        state.mul_(g[t].exp().unsqueeze(-2))
        delta=(v[t]-torch.bmm(state,k[t].unsqueeze(-1)).squeeze(-1))*b[t].unsqueeze(-1)
        state.add_(delta.unsqueeze(-1)*k[t].unsqueeze(-2))
        out[t]=torch.bmm(state,q[t].unsqueeze(-1)).squeeze(-1)
    return out.to(torch.bfloat16),state.unsqueeze(0)
def inputs(length):
    outer=torch.load(P/"inputs/fixtures"/("prefill_full_l"+str(length)+".pt"),weights_only=False)["args"]
    mixed,raw_gate,raw_beta,_,weight,bias,alog,dtbias=outer[:8]
    idx=outer[12].int().contiguous();cu=outer[13].int().contiguous()
    conv=outer[10].clone()
    bias=torch.empty(0) if bias is None else bias.float().contiguous()
    qkv=torch.ops.kda_short_conv_fused_v2.prefill(mixed.T,weight.T.contiguous(),bias,conv,
        outer[14].gt(0),idx,cu,1 if length<=2048 else max(1,length//64)).T
    q,k,v=[x.view(length,32,128) for x in qkv.split(4096,dim=1)]
    gate=raw_gate.float().reshape(length,32,128).clone().add_(dtbias.float().reshape(1,32,128))
    factor=alog.float().reshape(1,32,1).exp()
    if math.isnan(outer[15]):
        torch.ops.aten.softplus.out(gate,1,20,out=gate);gate.mul_(factor.neg())
    else:gate.mul_(factor).sigmoid_().mul_(outer[15])
    beta=raw_beta.float().reshape(length,32).sigmoid_().contiguous()
    initial=outer[11][int(idx[0]):int(idx[0])+1].clone()
    return q,k,v,gate,beta,initial
checks=[];samples=[];summaries=[]
with torch.inference_mode():
    for length in sorted({j["length"] for j in cfg["jobs"]}):
        require_live(args.isolation_dir)
        q,k,v,g,b,s0=inputs(length);state=s0.clone();out=torch.empty_like(q)
        original.reserve(q,k,v,g,b,state,out,len(workers))
        idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,length],dtype=torch.int32)
        new.reserve(q,k,v,g,b,state,out,len(workers))
        def call(which):
            state.copy_(s0)
            return original.run_out(q,k,v,g,b,state,out,len(workers)) if which=="original" else new.run_core_out(q,k,v,g,b,state,idx,cu,out)[2]
        call("original");expected=(out.clone(),state.clone())
        call("new")
        errors=[error(x,r) for x,r in zip((out,state),expected)]
        assert all(x["bitwise"] and x["finite"] for x in errors),(length,errors)
        checks.append({"length":length,"comparison":"original/new","errors":errors})
        if length==1024:
            # Different data/storage and nonzero state; change layers and slots
            # after reserve, then continue the recurrence with a partial tail.
            for seed in (21,22,23):
                gen=torch.Generator().manual_seed(seed)
                qs,ks,vs=[torch.randn((65,32,128),generator=gen).to(torch.bfloat16) for _ in range(3)]
                gs=-torch.rand((65,32,128),generator=gen)*0.1
                bs=torch.rand((65,32),generator=gen)
                states=torch.randn((4,32,128,128),generator=gen)*0.01
                before=states.clone();output=torch.empty_like(qs);slot=seed%4
                qi=torch.tensor([slot],dtype=torch.int32);qc=torch.tensor([0,65],dtype=torch.int32)
                new.run_core_out(qs,ks,vs,gs,bs,states,qi,qc,output)
                ref=reference(qs,ks,vs,gs,bs,before[slot:slot+1])
                errs=[error(x,r) for x,r in zip((output,states[slot:slot+1]),ref)]
                assert all(e["finite"] and e["nrms"]<=1e-4 for e in errs),errs
                assert all(torch.equal(states[i],before[i]) for i in range(4) if i!=slot)
                # Same cached shape, entirely new allocations on next seed.
                checks.append({"comparison":"new/independent FP32","seed":seed,
                    "tokens":65,"slot":slot,"errors":errs,"unselected_slots_unchanged":True})
                first=states[slot:slot+1].clone()
                new.run_core_out(qs,ks,vs,gs,bs,states,qi,qc,output)
                ref=reference(qs,ks,vs,gs,bs,first)
                errs=[error(x,r) for x,r in zip((output,states[slot:slot+1]),ref)]
                assert all(e["finite"] and e["nrms"]<=1e-4 for e in errs),errs
                checks.append({"comparison":"nonzero-state continuation","seed":seed,"errors":errs})
        # Check V boundary numerical agreement for every requested workload.
        state.copy_(s0);V.run_value_out(q,k,v,g,b,state,idx,cu,out,32,8,3)
        errs=[error(x,r) for x,r in zip((out,state),expected)]
        assert all(e["finite"] and e["nrms"]<=0.02 for e in errs),(length,errs)
        checks.append({"length":length,"comparison":"V/original","errors":errs,"nrms_limit":0.02})
        call("original");call("new");counts=(original.growth(),new.growth())
        pairs=[]
        for rep in range(3):
            clocks=[]
            for role,which in (("A1","original"),("C","new"),("A2","original")):
                require_live(args.isolation_dir)
                ms=call(which)
                assert counts==(original.growth(),new.growth()),"workspace grew in timer"
                assert torch.equal(out,expected[0]) and torch.equal(state,expected[1]),"unstable results"
                samples.append({"length":length,"round":rep,"role":role,"variant":which,"cpp_ms":ms})
                clocks.append(ms)
            a,c,z=clocks
            pairs.append({"ratio":(a+z)/(2*c),"aa_pct":100*abs(a-z)/((a+z)/2),
                "original_ms":(a+z)/2,"new_ms":c})
        ratio=statistics.median(x["ratio"] for x in pairs)
        summaries.append({"length":length,"original_ms":statistics.median(x["original_ms"] for x in pairs),
            "new_ms":statistics.median(x["new_ms"] for x in pairs),"original_over_new":ratio,
            "relative_latency_difference_pct":100*(1/ratio-1),"within_10pct":abs(1/ratio-1)<=0.1,
            "median_aa_pct":statistics.median(x["aa_pct"] for x in pairs),
            "max_aa_pct":max(x["aa_pct"] for x in pairs),"pairs":pairs})
        print("LLAMA_TRANSPLANT_PARITY",length,summaries[-1],flush=True)
audit=new.affinity().tolist()
assert [r[0] for r in audit]==workers and all(r[1]==1 and r[2]==len(workers) for r in audit)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt={"complete":all(r["within_10pct"] for r in summaries),"numerical_complete":True,
    "performance_parity_tolerance_pct":10,"summaries":summaries,"samples":samples,"checks":checks,
    "worker_affinity":audit,"workspace_growth_main":0,"no_dropped_samples":True,
    "original_binary_sha256":sha(B/"llama_cpp/adapter/kda_llama_cpp.so"),
    "new_build":json.loads((B/"llama_cpp/stack_manifest.json").read_text()),
    "timer":"same C++ body: checks, external data bindings, output zero, original ggml_graph_compute; no Python/C10 or reserve",
    "source_sha256":sha(__file__)}
Path(args.dest).write_text(json.dumps(receipt,indent=2)+"\n")
assert receipt["complete"],"Observed transplant performance mismatch; inspect before serving run"
print("LLAMA_TRANSPLANT_VERIFY_COMPLETE",flush=True)
