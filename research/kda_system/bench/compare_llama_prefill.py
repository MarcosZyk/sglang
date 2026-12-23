"""One isolated kernel-only comparison of G, upstream llama.cpp, and V."""
from pathlib import Path
import argparse,csv,hashlib,json,math,os,resource,statistics,sys,time
assert Path("/.dockerenv").exists(),"Use Docker"
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
P=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(P/"bench"))
parser=argparse.ArgumentParser()
parser.add_argument("--config",required=True)
parser.add_argument("--dest",required=True)
parser.add_argument("--isolation-dir")
parser.add_argument("--export-only",action="store_true")
parser.add_argument("--child",action="store_true")
a=parser.parse_args()
cfg=json.loads(Path(a.config).read_text())
dest=Path(a.dest);dest.mkdir(parents=True,exist_ok=True)
def export_main(folder):
    pairs=json.loads((folder/"pairs.json").read_text())
    rows=[]
    for length in sorted({x["length"] for x in pairs}):
        local=[x for x in pairs if x["length"]==length]
        rows.append({"cores":64,"batch":1,"length":length,
            **{n+"_ms":statistics.median(x[n+"_ms"] for x in local) for n in ("G","L","V")},
            **{n+"_to_V":statistics.median(x[n+"_to_V"] for x in local) for n in ("G","L")},
            **{n+"_aa_max_pct":max(x[n+"_aa_pct"] for x in local) for n in ("G","L")},
            "latency_statistic":"median of paired baseline means / median V arms",
            "speedup_statistic":"median of direct pair ratios",
            "G_stability":"large observed A/A spike" if max(x["G_aa_pct"] for x in local)>10 else "observed A/A <= 5.42%"})
    with (folder/"main.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (folder/"main.json").write_text(json.dumps(rows,indent=2)+"\n")
if a.export_only:
    export_main(dest)
    print("LLAMA_PREFILL_EXPORT_COMPLETE",flush=True)
    sys.exit(0)
assert a.isolation_dir,"Use the isolated runner"

from cpu_plan import plan
from openmp_config import configure,pin
from isolation_watch import require_live
placement=plan(cfg["cores"],cfg["worker_order"])
workers=placement["worker_cpus"]
if not a.child:
    env=dict(os.environ)
    configure(env,workers,cfg["openmp_runtime"])
    env.update(OMP_NUM_THREADS=str(len(workers)),MKL_NUM_THREADS=str(len(workers)),
        OMP_THREAD_LIMIT=str(len(workers)),OMP_MAX_ACTIVE_LEVELS="1",OMP_WAIT_POLICY="ACTIVE",
        OPENBLAS_NUM_THREADS="1")
    os.execve(sys.executable,[sys.executable,*sys.argv,"--child"],env)
require_live(a.isolation_dir)
os.sched_setaffinity(0,set(workers))
import torch
torch.set_num_threads(len(workers));torch.set_num_interop_threads(1)
B=P/"build/native"
private=B/cfg["prefill_binary_directory"]
for name,directory in (("kda_head_reuse_20261202",private),
        ("kda_paper_gpu_v7_audit",B/"kda_paper_gpu_v7_audit"),
        ("kda_short_conv_fused_v2_20261128",B/"kda_short_conv_fused_v2_20261128"),
        ("kda_llama_cpp",B/"llama_cpp/adapter")):
    torch.ops.load_library(str(directory/(name+".so")))
pin(workers,B)
torch.ops.load_library(str(B/cfg.get("float_env_binary_directory","kda_float_env")/"kda_float_env.so"))
FLOAT_ENV=torch.ops.kda_float_env
FLOAT_ENV.set(True)

L=torch.ops.kda_llama_cpp
V=torch.ops.kda_prefill_ablation
G=torch.ops.kda_paper_gpu_v7
def write(path,value):
    path.write_text(json.dumps(value,indent=2)+"\n")
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def err(x,r):
    x=x.float();r=r.float();d=x-r
    return {"finite":bool(torch.isfinite(x).all()),"nrms":float(d.square().mean().sqrt()/
        r.square().mean().sqrt().clamp_min(1e-30)),"max_abs":float(d.abs().max())}
def bind_audit():
    rows=L.affinity().tolist()
    assert [r[0] for r in rows]==workers and all(r[1]==1 and r[2]==len(workers) for r in rows),rows
    fp=FLOAT_ENV.probe().tolist()
    assert [r[0] for r in fp]==workers and all((r[2]&0x8040)==0x8040 for r in fp),fp
    return rows
def operands(capture):
    outer=torch.load(capture,weights_only=False)["args"]
    mixed,raw_gate,raw_beta,_,weight,bias,alog,dtbias=outer[:8]
    T=mixed.shape[0];H=outer[11].shape[1]
    assert T==int(capture.stem.rsplit("l",1)[-1]) and H==32
    idx=outer[12].int().contiguous();cu=outer[13].int().contiguous()
    assert idx.numel()==1 and idx[0]>=0 and cu.tolist()==[0,T]
    conv=outer[10].clone();trans=mixed.T
    grain=1 if trans.stride(1)>mixed.shape[1] and T<=2048 else max(1,T//64)
    bias=torch.empty(0) if bias is None else bias.float().contiguous()
    qkv=torch.ops.kda_short_conv_fused_v2.prefill(trans,weight.T.contiguous(),bias,
        conv,outer[14].gt(0),idx,cu,grain).T
    qkv=qkv.contiguous()
    gate=raw_gate.float().reshape(T,H,128).clone()
    gate.add_(dtbias.float().reshape(1,H,128))
    factor=alog.float().reshape(1,H,1).exp()
    safe=not math.isnan(outer[15])
    if safe:gate.mul_(factor).sigmoid_().mul_(outer[15])
    else:torch.ops.aten.softplus.out(gate,1,20,out=gate);gate.mul_(factor.neg())
    beta=raw_beta.float().reshape(T,H).sigmoid_().contiguous()
    initial=outer[11][int(idx[0]):int(idx[0])+1].clone()
    prefix=gate.clone().view(-1,64,H,128)
    for t in range(1,64):prefix[:,t].add_(prefix[:,t-1])
    return qkv,gate,beta,initial,prefix.view(T,H,128),safe
@torch.inference_mode()
def reference(q,k,v,g,b,state):
    q=q.float();k=k.float();v=v.float()
    q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()/math.sqrt(128)
    k=k/(k.square().sum(-1,keepdim=True)+1e-6).sqrt()
    s=state[0].clone();out=torch.empty_like(q)
    for t in range(q.shape[0]):
        s.mul_(g[t].exp().unsqueeze(-2))
        delta=(v[t]-torch.bmm(s,k[t].unsqueeze(-1)).squeeze(-1))*b[t].unsqueeze(-1)
        s.add_(delta.unsqueeze(-1)*k[t].unsqueeze(-2))
        out[t]=torch.bmm(s,q[t].unsqueeze(-1)).squeeze(-1)
    return out.to(torch.bfloat16),s.unsqueeze(0)
@torch.inference_mode()
def main():
    all_samples=[];all_pairs=[];table=[];functional=[];audits={}
    for length in cfg["lengths"]:
        require_live(a.isolation_dir)
        capture=P/"inputs/fixtures"/("prefill_full_l"+str(length)+".pt")
        source,gate_source,beta_source,initial,prefix_source,safe=operands(capture)
        packed=torch.empty_like(source)
        q,k,v=[x.view(length,32,128) for x in packed.split(32*128,dim=1)]
        gate=torch.empty_like(gate_source);beta=torch.empty_like(beta_source)
        prefix=torch.empty_like(prefix_source);state=torch.empty_like(initial)
        output=torch.empty_like(q)
        idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,length],dtype=torch.int32)
        def refresh():
            packed.copy_(source);gate.copy_(gate_source);beta.copy_(beta_source)
            prefix.copy_(prefix_source);state.copy_(initial)
        refresh()
        L.reserve(q,k,v,gate,beta,state,output,len(workers))
        def call(name):
            refresh()
            if name=="L":return L.run_out(q,k,v,gate,beta,state,output,len(workers))
            if name=="G":return G.run_out(q,k,v,prefix,beta,state,idx,cu,output,64,safe)[2]
            return V.run_value_out(q,k,v,gate,beta,state,idx,cu,output,32,8,3)[2]
        if length==cfg["lengths"][0]:
            # Independent recurrence check with nonzero state and a non-chunk-aligned tail.
            small=65
            qs,ks,vs=[x[:small] for x in (q,k,v)]
            gs=gate[:small].contiguous();bs=beta[:small].contiguous()
            s0=torch.randn((1,32,128,128),generator=torch.Generator().manual_seed(20261222))*0.01
            st=s0.clone();out=torch.empty((small,32,128),dtype=torch.bfloat16)
            L.reserve(qs,ks,vs,gs,bs,st,out,len(workers))
            L.run_out(qs,ks,vs,gs,bs,st,out,len(workers))
            ref=reference(qs,ks,vs,gs,bs,s0)
            errors=[err(x,r) for x,r in zip((out,st),ref)]
            assert all(e["finite"] and e["nrms"]<=0.0001 for e in errors),errors
            functional.append({"length":small,"comparison":"L/independent_FP32_recurrence",
                "nonzero_state":True,"nrms_limit":0.0001,"errors":errors})
            L.reserve(q,k,v,gate,beta,state,output,len(workers))
        validated={}
        for name in ("G","L","V"):
            for _ in range(2):call(name)
            validated[name]=(output.clone(),state.clone())
            audits[str(length)+"_"+name]=bind_audit()
        for name in ("L","V"):
            errors=[err(x,r) for x,r in zip(validated[name],validated["G"])]
            assert all(e["finite"] and e["nrms"]<=0.02 for e in errors),(length,name,errors)
            functional.append({"length":length,"comparison":name+"/G","nrms_limit":0.02,"errors":errors})
        growth=(G.growth(),V.growth(),L.growth())
        pairs=[]
        for rep in range(cfg["pairs"]):
            require_live(a.isolation_dir)
            measured={}
            # Two embedded A/C/A pairs share the central V call.
            for role,name in (("G1","G"),("L1","L"),("V","V"),("L2","L"),("G2","G")):
                ms=call(name)
                assert growth==(G.growth(),V.growth(),L.growth()),"timed workspace growth"
                assert torch.equal(output,validated[name][0]) and torch.equal(state,validated[name][1]),(name,"unstable output")
                row={"length":length,"round":rep,"role":role,"variant":name,"cpp_ms":ms}
                all_samples.append(row);measured[role]=ms
            gm=(measured["G1"]+measured["G2"])/2
            lm=(measured["L1"]+measured["L2"])/2
            vm=measured["V"]
            row={"length":length,"round":rep,"G_ms":gm,"L_ms":lm,"V_ms":vm,
                "G_to_V":gm/vm,"L_to_V":lm/vm,
                "G_aa_pct":100*abs(measured["G1"]-measured["G2"])/gm,
                "L_aa_pct":100*abs(measured["L1"]-measured["L2"])/lm}
            pairs.append(row);all_pairs.append(row)
            print("LLAMA_PREFILL_PAIR",json.dumps(row),flush=True)
        chosen=sorted(pairs,key=lambda x:x["L_to_V"])[len(pairs)//2]
        summary=dict(chosen,cores=len(workers),batch=1,
            G_to_V_median=statistics.median(x["G_to_V"] for x in pairs),
            L_to_V_median=statistics.median(x["L_to_V"] for x in pairs),
            G_aa_max_pct=max(x["G_aa_pct"] for x in pairs),
            L_aa_max_pct=max(x["L_aa_pct"] for x in pairs),
            G_min_ms=min(x["G_ms"] for x in pairs),G_max_ms=max(x["G_ms"] for x in pairs),
            L_min_ms=min(x["L_ms"] for x in pairs),L_max_ms=max(x["L_ms"] for x in pairs),
            V_min_ms=min(x["V_ms"] for x in pairs),V_max_ms=max(x["V_ms"] for x in pairs),
            capture_sha256=sha(capture))
        table.append(summary)
        L.release()
        write(dest/"functional.json",functional)
        write(dest/"pairs.json",all_pairs)
        write(dest/"summary.json",table)
        del validated,source,packed,q,k,v,gate,prefix,beta,state,output
    (dest/"samples.jsonl").write_text("".join(json.dumps(x)+"\n" for x in all_samples))
    write(dest/"worker_audits.json",audits)
    with (dest/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write(dest/"provenance.json",{
        "complete":True,"config":cfg,"cpu_plan":placement,"model_loads":0,
        "float_env_policy":"FTZ+DAZ on for all actual workers","mxcsr":FLOAT_ENV.probe().tolist(),
        "scope":"kernel-only, common frozen real layer inputs; not fresh serving latency",
        "timer":"C++ body; G/V unchanged run_out; L includes GGML graph dispatch, BF16-to-FP32 casts, QK normalization, recurrence, BF16 output and final state writeback",
        "outside_timer":"common conv, gate/beta activation, G chunk prefix, identical persistent input refresh and initial state restore",
        "precision":"common BF16 QKV, FP32 gate/beta/state, BF16 output; unmodified GGML recurrence arithmetic FP32",
        "cache_policy":"normal prefill input replay, explicit same input refresh, no decode cold-cache policy",
        "sampling":"3 rounds G1,L1,V,L2,G2; embedded G/V/G and L/V/L pairs share V; no dropped samples",
        "table":"one shared round per length chosen by median L/V, all three latency columns and their ratios from that round",
        "workspace_growth_main":0,"llama_build":json.loads((B/"llama_cpp/manifest.json").read_text()),
        "sources":{str(p.relative_to(P)):sha(p) for p in (Path(__file__),P/"native/llama_cpp.cpp")},
        "native_sha256":sha(private/"kda_head_reuse_20261202.so"),
        "G_sha256":sha(B/"kda_paper_gpu_v7_audit/kda_paper_gpu_v7_audit.so"),
        "torch_version":torch.__version__,"openmp_runtime":"iomp","openmp_sha256":sha("/opt/.venv/lib/libiomp5.so"),
        "openmp_mapping":"GGML_OPENMP=ON; shared iomp and ordered affinity; no additional pthread worker pool",
        "loaded_openmp_libraries":[line.strip() for line in Path("/proc/self/maps").read_text().splitlines()
            if "libiomp" in line or "libgomp" in line],
        "samples":len(all_samples),"direct_pairs":2*len(all_pairs)})
    export_main(dest)
    require_live(a.isolation_dir)
    write(dest/"complete.json",{"complete":True,"lengths":cfg["lengths"],"samples":len(all_samples),
        "direct_pairs":2*len(all_pairs),"model_loads":0,"functional_passed":True})
    print("LLAMA_PREFILL_COMPLETE",json.dumps(table),flush=True)
main()
