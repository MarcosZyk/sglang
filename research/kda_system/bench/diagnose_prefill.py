"""Docker-only prefill module ablation on one real, captured KDA layer input."""
from pathlib import Path
import argparse, csv, hashlib, json, os, statistics, subprocess, sys, time
assert Path("/.dockerenv").exists(), "Use Docker"
import resource
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
HERE=Path(__file__).resolve().parent
PACKAGE=HERE.parent
sys.path.insert(0,str(HERE))
p=argparse.ArgumentParser()
p.add_argument("--config");p.add_argument("--dest",required=True)
p.add_argument("--isolation-dir");p.add_argument("--capture")
p.add_argument("--functional-only",action="store_true")
p.add_argument("--child",action="store_true")
args=p.parse_args()
DEST=Path(args.dest);DEST.mkdir(parents=True,exist_ok=True)
CFG=json.loads(Path(args.config).read_text()) if args.config else {"cores":64,"worker_order":"interleaved"}
FLOW_VALUE=CFG.get("study")=="flow_value"
FLOW=CFG.get("study") in ("flow","flow_value")
SPLIT=CFG.get("study")=="operand_split"
# Legacy configs retain their measured node definitions; new studies opt into the common merge.
COMMON_MERGE=bool(CFG.get("common_incoming_merge",False))
if args.capture is None:args.capture=CFG.get("capture_path")
def write(path,value):path.write_text(json.dumps(value,indent=2)+"\n")
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
if not args.child:
    if not args.functional_only and not args.capture and not CFG.get("capture_paths"):
        assert args.config and args.isolation_dir and CFG.get("capture")
        subprocess.run([sys.executable,str(HERE/"run_once.py"),"--config",args.config,
            "--dest",str(DEST),"--isolation-dir",args.isolation_dir,"--warm-only"],check=True)
        status=json.loads((DEST/"load0/status.json").read_text())
        assert status["complete"] and status["server_exited"] and not status["main_executed"]
        captures=list((DEST/"load0/captures").glob("*/prefill.pt"))
        assert len(captures)==(len(CFG["jobs"]) if FLOW_VALUE else 1),captures
    from cpu_plan import plan
    from openmp_config import configure
    placement=plan(CFG["cores"],CFG.get("worker_order","interleaved"))
    env=dict(os.environ)
    worker_count=4 if args.functional_only else CFG["cores"]
    configure(env,placement["worker_cpus"],CFG.get("openmp_runtime","iomp"))
    env.update(OMP_NUM_THREADS=str(worker_count),MKL_NUM_THREADS=str(worker_count),
        OMP_THREAD_LIMIT=str(worker_count),OMP_MAX_ACTIVE_LEVELS="1",
        OMP_WAIT_POLICY="ACTIVE",OPENBLAS_NUM_THREADS="1")
    os.execve(sys.executable,[sys.executable,*sys.argv,"--child"],env)
from cpu_plan import plan
placement=plan(CFG["cores"],CFG.get("worker_order","interleaved"))
worker_cpus=placement["worker_cpus"]
if args.functional_only:
    allowed=os.sched_getaffinity(0)
    worker_cpus=[c for c in worker_cpus if c in allowed][:4]
    assert len(worker_cpus)==4
os.sched_setaffinity(0,set(worker_cpus))
import torch
torch.set_num_threads(len(worker_cpus));torch.set_num_interop_threads(1)
BUILD=PACKAGE/"build/native"
PRIVATE_BUILD=BUILD/CFG.get("prefill_binary_directory","kda_head_reuse_20261202")
for name in ("kda_head_reuse_20261202","kda_state_io_cw_20261202",
             "kda_short_conv_fused_v2_20261128")+(("kda_paper_gpu_v7_audit",) if FLOW else ()):
    directory=PRIVATE_BUILD if name=="kda_head_reuse_20261202" else BUILD/name
    torch.ops.load_library(str(directory/(name+".so")))
from openmp_config import pin
pin(worker_cpus,BUILD)
torch.ops.load_library(str(BUILD/CFG.get("float_env_binary_directory","kda_float_env")/"kda_float_env.so"))
FLOAT_ENV=torch.ops.kda_float_env
FLOAT_ENV.set(True)

OP=torch.ops.kda_prefill_ablation
VARIANTS={"N":(64,1,4 if COMMON_MERGE else 0),"R":(64,1,5 if COMMON_MERGE else 1),
          "RP":(64,1,3),"A":(32,8,3),"A_no_R":(32,8,2),
          "A_no_P":(32,8,5 if COMMON_MERGE else 1)}
EDGES=[("register","N","R"),("operand_gemm","R","RP"),("chunk_window","RP","A"),
       ("total","N","A"),("register_at_A","A_no_R","A"),
       ("operand_gemm_at_A","A_no_P","A")]
if FLOW:
    VARIANTS={"G":(64,None,None),"N":(64,1,4 if COMMON_MERGE else 0),"A":(32,8,3)}
    EDGES=[("G_to_N","G","N"),("N_to_A","N","A"),("G_to_A","G","A")]
    GOP=torch.ops.kda_paper_gpu_v7
    if FLOW_VALUE:
        VARIANTS["V"]=(32,8,3)
        EDGES=[("G_to_N","G","N"),("N_to_A","N","A"),
               ("A_to_V","A","V"),("G_to_V","G","V")]
        assert COMMON_MERGE and CFG["cores"]==64
        if CFG.get("edges"):EDGES=[tuple(e) for e in CFG["edges"]]
if SPLIT:
    # Register policy fixed on; factor operand preparation and incoming GEMM merging.
    VARIANTS={"N":(64,1,0),"R":(64,1,1),"R_pack":(64,1,7),"R_merge":(64,1,5),
        "RP":(64,1,3),"A_off":(32,8,1),"A_pack":(32,8,7),"A_merge":(32,8,5),"A":(32,8,3)}
    EDGES=[("c64_merge_only","R","R_merge"),("c64_pack_after_merge","R_merge","RP"),
        ("c64_pack_only","R","R_pack"),("c64_combined","R","RP"),
        ("a_merge_only","A_off","A_merge"),("a_pack_after_merge","A_merge","A"),
        ("a_pack_only","A_off","A_pack"),("a_combined","A_off","A")]
PREFIX=None
SAFE_GATE=False
FLOW_INPUTS=None
FLOW_SOURCES=None
def counters():
    result={"native":OP.growth()}
    if FLOW:result.update(G=GOP.growth(),G_initialized_bytes=GOP.initialized_bytes())
    return result
def operands(outer):
    a=list(outer)
    mixed,raw_gate,raw_beta,_,weight,bias,alog,dtbias=a[:8]
    state=a[11].clone();idx=a[12].clone();cu=a[13].clone();prefix=a[14]
    T=mixed.shape[0];H=state.shape[1]
    trans=mixed.T
    grain=1 if trans.stride(1)>mixed.shape[1] and T<=2048 else max(1,T//min(CFG["cores"],64))
    bias=torch.empty(0,dtype=torch.float32) if bias is None else bias.float().contiguous()
    conv=a[10].clone()
    qkv=torch.ops.kda_short_conv_fused_v2.prefill(trans,weight.T.contiguous(),bias,
        conv,prefix.gt(0),idx,cu,grain).T
    q,k,v=[x.view(T,H,128) for x in qkv.split(H*128,dim=1)]
    gate=raw_gate.float().reshape(T,H,128)
    factor=alog.float().reshape(1,H,1).exp()
    gate.add_(dtbias.float().reshape(1,H,128))
    if __import__("math").isnan(a[15]):
        torch.ops.aten.softplus.out(gate,1,20,out=gate)
        factor.neg_();gate.mul_(factor)
    else:gate.mul_(factor).sigmoid_().mul_(a[15])
    beta=raw_beta.float().reshape(T,H).sigmoid_()
    return [q,k,v,gate,beta,state,idx,cu],conv
def init_flow_buffers(values):
    global PREFIX,FLOW_INPUTS,FLOW_SOURCES
    T,H,D=values[0].shape
    assert values[0].stride(0)==3*H*D
    assert values[1].data_ptr()-values[0].data_ptr()==H*D*2
    assert values[2].data_ptr()-values[0].data_ptr()==2*H*D*2
    source=values[0].as_strided((T,3*H*D),(3*H*D,1),values[0].storage_offset())
    packed=torch.empty_like(source)
    q,k,v=[x.view(T,H,D) for x in packed.split(H*D,dim=1)]
    gate=torch.empty_like(values[3]);beta=torch.empty_like(values[4])
    prefix=torch.empty_like(PREFIX) if PREFIX is not None else None
    FLOW_SOURCES=(source,values[3],values[4],PREFIX)
    FLOW_INPUTS=[q,k,v,gate,beta,*values[5:]]
    PREFIX=prefix
    return packed
def refresh_flow_inputs(packed):
    packed.copy_(FLOW_SOURCES[0])
    FLOW_INPUTS[3].copy_(FLOW_SOURCES[1])
    FLOW_INPUTS[4].copy_(FLOW_SOURCES[2])
    if PREFIX is not None:PREFIX.copy_(FLOW_SOURCES[3])
    return FLOW_INPUTS
def error(value,reference):
    x=value.float();r=reference.float();d=x-r
    return {"bitwise":torch.equal(value,reference),"finite":bool(torch.isfinite(x).all()),
        "nrms":float(d.square().mean().sqrt()/r.square().mean().sqrt().clamp_min(1e-30)),
        "max_abs":float(d.abs().max()) if d.numel() else 0.}
def replay(values,name,output,state):
    state.copy_(values[5])
    if name=="G":return GOP.run_out(*values[:3],PREFIX,values[4],state,*values[6:],output,64,SAFE_GATE)
    op=OP.run_value_out if name=="V" else OP.run_out
    return op(*values[:5],state,*values[6:],output,*VARIANTS[name])
@torch.inference_mode()
def functional(capture,dest):
    outer=torch.load(capture,weights_only=False)["args"]
    values,conv=operands(outer)
    checks=[]
    # Partial/padded chunks, strided QKV, nonzero states, unequal requests,
    # inactive slots and an empty sequence all exercise actual contracts.
    generator=torch.Generator().manual_seed(20261221)
    for lengths,slots in (([1],[0]),([31],[0]),([32],[0]),([33],[0]),
            ([63],[0]),([64],[0]),([65],[0]),([129],[0]),
            ([33,65],[1,0]),([31,0,33],[1,-1,0]),([31,33],[-1,0])):
        T=sum(lengths);q,k,v,g,b=values[:5]
        local=[q[:T],k[:T],v[:T],g[:T].contiguous(),b[:T].contiguous(),
            torch.randn((2,q.shape[1],128,128),generator=generator)*0.01,
            torch.tensor(slots,dtype=torch.int32),
            torch.tensor([0,*__import__("itertools").accumulate(lengths)],dtype=torch.int32)]
        out=torch.empty(q[:T].shape,dtype=torch.bfloat16);state=torch.empty_like(local[5])
        refs={}
        for C in (32,64):
            s=local[5].clone()
            if C==32:
                ref,_=torch.ops.kda_head_reuse.prefill(*local[:5],s,*local[6:],32,1,8,0,2,0,True)
            else:
                ref,_=torch.ops.kda_cw64.prefill(*local[:5],s,*local[6:],64,1,1,0,1,0,True,0)
            refs[C]=(ref.clone(),s.clone())
            for flags in range(8 if SPLIT or COMMON_MERGE else 4):
                state.copy_(local[5])
                o,_,_=OP.run_out(*local[:5],state,*local[6:],out,C,1,flags)
                errors=[error(o,refs[C][0]),error(state,refs[C][1])]
                assert all(e["finite"] and e["bitwise"] for e in errors),(lengths,slots,C,flags,errors)
                checks.append({"lengths":lengths,"slots":slots,"C":C,"flags":flags,"errors":errors})
            state.copy_(local[5])
            o,_,_=OP.run_out(*local[:5],state,*local[6:],out,C,8,3)
            assert torch.equal(o,refs[C][0]) and torch.equal(state,refs[C][1])
    # Full real capture and all paper configurations.
    output=torch.empty(values[0].shape,dtype=torch.bfloat16);state=torch.empty_like(values[5])
    full={}
    for name in VARIANTS:
        o,_,_=replay(values,name,output,state);full[name]=(o.clone(),state.clone())
    for name,(o,s) in full.items():
        reference=full["RP" if VARIANTS[name][0]==64 else "A"]
        errors=[error(o,reference[0]),error(s,reference[1])]
        assert all(e["finite"] and e["bitwise"] for e in errors),(name,errors)
        checks.append({"variant":name,"reference":"same_C_all_optimized","errors":errors})
    for pv in (2,4):
        s=values[5].clone()
        o,_=torch.ops.kda_head_reuse.prefill(*values[:5],s,*values[6:],32,pv,8,0,2,0,True)
        errors=[error(o,full["A"][0]),error(s,full["A"][1])]
        assert all(e["finite"] and e["bitwise"] for e in errors),(pv,errors)
        checks.append({"production_private_pv":pv,"errors":errors})
    if capture.resolve()==(PACKAGE/"inputs/fixtures/prefill.pt").resolve():
        gold=torch.load(PACKAGE/"inputs/fixtures/reference_outputs.pt",weights_only=False)["S2"]
        assert torch.equal(full["A"][1],gold["state"]) and torch.equal(conv,gold["conv_state"])
        checks.append({"frozen_S2_state_conv_bitwise":True})
    cross=[error(x,y) for x,y in zip(full["A"],full["N"])]
    assert all(e["finite"] and e["nrms"]<=0.02 for e in cross),cross
    checks.append({"comparison":"A/N_cross_C","nrms_limit":0.02,"errors":cross})
    # Every rejected contract must leave the output/state intact.
    bad=values[6].clone();bad.fill_(values[5].shape[0])
    state.copy_(values[5]);output.fill_(42)
    try:OP.run_out(*values[:5],state,bad,values[7],output,32,8,3)
    except RuntimeError:pass
    else:raise AssertionError("invalid slot accepted")
    assert torch.equal(state,values[5]) and bool((output==42).all())
    receipt={"complete":True,"capture":str(capture),"capture_sha256":sha(capture),
        "shape":list(values[0].shape),"checks":checks,"performance_samples":0,
        "same_C_contract":"bitwise output and complete canonical state",
        "cross_C_contract":"finite and NRMS <= 0.02, declared before sampling"}
    write(dest,receipt)
    print("PREFILL_ABLATION_FUNCTIONAL_COMPLETE",len(checks),flush=True)
    return values,full
@torch.inference_mode()
def functional_flow(capture,dest):
    global PREFIX,SAFE_GATE
    outer=torch.load(capture,weights_only=False)["args"]
    values,_=operands(outer)
    assert values[0].shape[0]%64==0 and values[6].numel()==1
    PREFIX=values[3].clone()
    chunks=PREFIX.view(-1,64,values[0].shape[1],128)
    for i in range(1,64):chunks[:,i].add_(chunks[:,i-1])
    SAFE_GATE=not __import__("math").isnan(outer[15])
    output=torch.empty(values[0].shape,dtype=torch.bfloat16)
    state=torch.empty_like(values[5]);full={};checks=[]
    if FLOW_VALUE and (args.functional_only or values[0].shape[0]==CFG["lengths"][0]):
        generator=torch.Generator().manual_seed(20261222)
        for lengths,slots in (([1],[0]),([33],[0]),([65],[0]),([33,65],[1,0]),([31,0,33],[1,-1,0])):
            T=sum(lengths)
            local=[*values[:3],values[3][:T].contiguous(),values[4][:T].contiguous(),
                torch.randn((2,32,128,128),generator=generator)*0.01,
                torch.tensor(slots,dtype=torch.int32),
                torch.tensor([0,*__import__("itertools").accumulate(lengths)],dtype=torch.int32)]
            local[:3]=[x[:T] for x in local[:3]]
            out=torch.empty(local[0].shape,dtype=torch.bfloat16);st=local[5].clone()
            ref,_,_=OP.run_out(*local[:5],st,*local[6:],out,32,8,3)
            ref=ref.clone();ref_state=st.clone();st.copy_(local[5])
            actual,_,_=OP.run_value_out(*local[:5],st,*local[6:],out,32,8,3)
            errors=[error(actual,ref),error(st,ref_state)]
            assert all(e["finite"] and e["bitwise"] for e in errors),(lengths,slots,errors)
            checks.append({"comparison":"V/A_partial_nonzero_state","lengths":lengths,"slots":slots,"errors":errors})

    legacy_state=values[5].clone()
    legacy,_,_=GOP.core_prefill_prefix(*values[:3],PREFIX,values[4],legacy_state,
        *values[6:],64,True,SAFE_GATE,False)
    for name in VARIANTS:
        o,_,_=replay(values,name,output,state);full[name]=(o.clone(),state.clone())
    legacy_errors=[error(x,y) for x,y in zip(full["G"],(legacy,legacy_state))]
    assert all(e["finite"] and e["bitwise"] for e in legacy_errors),legacy_errors
    checks.append({"comparison":"G_run_out_vs_canonical_G","errors":legacy_errors})
    for name in (("N","A","V") if FLOW_VALUE else ("N","A")):
        errors=[error(x,y) for x,y in zip(full[name],full["G"])]
        assert all(e["finite"] and e["nrms"]<=0.02 for e in errors),(name,errors)
        checks.append({"comparison":name+"/G","errors":errors,"nrms_limit":0.02})
    state.copy_(values[5])
    old_a,_=torch.ops.kda_head_reuse.prefill(*values[:5],state,*values[6:],32,1,8,0,2,0,True)
    assert torch.equal(old_a,full["A"][0]) and torch.equal(state,full["A"][1])
    checks.append({"comparison":"A_vs_production_private_pv1","bitwise":True})
    if FLOW_VALUE:
        errors=[error(x,y) for x,y in zip(full["V"],full["A"])]
        assert all(e["finite"] and e["bitwise"] for e in errors),errors
        checks.append({"comparison":"V_vs_A_private_value_split","errors":errors})
        state.copy_(values[5])
        private_v,_=torch.ops.kda_head_reuse.prefill(*values[:5],state,*values[6:],32,2,8,0,2,0,True)
        errors=[error(x,y) for x,y in zip((private_v,state),full["V"])]
        assert all(e["finite"] and e["bitwise"] for e in errors),errors
        checks.append({"comparison":"V_vs_production_private_pv2","errors":errors})
    if COMMON_MERGE:
        state.copy_(values[5])
        previous_n,_,_=OP.run_out(*values[:5],state,*values[6:],output,64,1,0)
        errors=[error(x,y) for x,y in zip((previous_n,state),full["N"])]
        assert all(e["finite"] and e["bitwise"] for e in errors),errors
        checks.append({"comparison":"N_common_merge_vs_legacy_N","errors":errors})
    receipt={"complete":True,"capture":str(capture),"capture_sha256":sha(capture),
        "shape":list(values[0].shape),"safe_gate":SAFE_GATE,"checks":checks,
        "prefix":"FP32 chunk64 sequential sum of activated gates, outside all kernel timers",
        "performance_samples":0,"G_math":"unchanged canonical V7 core_prefill_prefix",
        "cross_algorithm_contract":"finite and NRMS <= 0.02, declared before sampling"}
    write(dest,receipt);print("PREFILL_FLOW_FUNCTIONAL_COMPLETE",checks,flush=True)
    return values,full
BASE_DEST=DEST
aggregate=[];aggregate_samples=[];representatives=[]
if FLOW_VALUE and not args.functional_only:
    lengths=CFG["lengths"]
    assert lengths and len(set(lengths))==len(lengths) and all(L in (1024,2048,4096,8192,16384,32768) for L in lengths)
    if CFG.get("capture_paths"):
        captures=[Path(CFG["capture_paths"][str(L)]) for L in lengths]
    else:
        rows=[json.loads(line) for line in (BASE_DEST/"load0/raw_samples.jsonl").read_text().splitlines()]
        capture_map={r["job"]["length"]:BASE_DEST/"load0/captures"/r["sample"]/"prefill.pt"
                     for r in rows if (BASE_DEST/"load0/captures"/r["sample"]/"prefill.pt").exists()}
        assert set(capture_map)==set(lengths),capture_map
        captures=[capture_map[L] for L in lengths]
else:
    captures=[Path(args.capture) if args.capture else (
        PACKAGE/"inputs/fixtures/prefill.pt" if args.functional_only else
        next((BASE_DEST/"load0/captures").glob("*/prefill.pt")))]
for capture in captures:
    DEST=BASE_DEST/("l"+str(lengths[captures.index(capture)])) if FLOW_VALUE and not args.functional_only else BASE_DEST
    DEST.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        values,validated=(functional_flow if FLOW else functional)(capture,DEST/"functional.json")
        if args.functional_only:sys.exit(0)
        length=values[0].shape[0]
        assert list(values[0].shape)==[length,32,128] and values[6].numel()==1
        assert length%64==0 and (not FLOW_VALUE or length in CFG["lengths"])
        output=torch.empty(values[0].shape,dtype=torch.bfloat16);state=torch.empty_like(values[5])
        packed=init_flow_buffers(values) if CFG.get("fresh_inputs_before_arm") else None
        audits={}
        for name in VARIANTS:
            for _ in range(2):
                current=refresh_flow_inputs(packed) if packed is not None else values
                replay(current,name,output,state)
            state.copy_(values[5])
            audit_op=OP.audit_value_out if name=="V" else OP.audit_out
            audit=audit_op(*values[:5],state,*values[6:],output,*(VARIANTS["N"] if name=="G" else VARIANTS[name])).tolist()
            assert [r[0] for r in audit]==placement["worker_cpus"] and all(r[1]==1 for r in audit)
            active_variant="N" if name=="G" else name
            assert all(r[10]==VARIANTS[active_variant][0] and r[11]==VARIANTS[active_variant][2] for r in audit)
            jobs=64 if name=="V" else 32
            assert sum(r[2] for r in audit)==jobs and sum(r[3] for r in audit)==jobs*((length+VARIANTS[name][0]-1)//VARIANTS[name][0])
            assert [sum(r[2] for r in audit if r[0]//40==g) for g in range(3)]==([0,32,32] if name=="V" else [0,16,16])
            if name=="V":
                assert all(r[12]==tid%32 and r[13]==tid//32 and r[14]==64 and r[15]==32 for tid,r in enumerate(audit))
                assert all(audit[h][0]//40==audit[h+32][0]//40 for h in range(32))
            audits["binding_after_G_via_N_audit" if name=="G" else name]=audit
            current=refresh_flow_inputs(packed) if packed is not None else values
            replay(current,name,output,state)
        baseline_growth=counters();samples=[];paired=[]
        before={"loadavg":Path("/proc/loadavg").read_text().strip(),"unix":time.time()}
        for module,base,candidate in EDGES:
            for rep in range(3):
                if args.isolation_dir:
                    from isolation_watch import require_live
                    require_live(args.isolation_dir)
                arm=[]
                for role,name in (("A1",base),("C",candidate),("A2",base)):
                    current=refresh_flow_inputs(packed) if packed is not None else values
                    _,_,ms=replay(current,name,output,state)
                    assert counters()==baseline_growth,(module,name,"workspace growth")
                    # No phase clocks or reductions run inside the main kernel timer.
                    assert torch.equal(output,validated[name][0]) and torch.equal(state,validated[name][1])
                    row={"module":module,"round":rep,"role":role,"variant":name,"cpp_ms":ms,
                        "length":length,"cores":CFG["cores"],"value_parts":2 if name=="V" else 1,
                        "C":VARIANTS[name][0],"W":VARIANTS[name][1],"flags":VARIANTS[name][2]}
                    samples.append(row);arm.append(ms)
                a=(arm[0]+arm[2])/2;c=arm[1]
                paired.append({"module":module,"round":rep,"baseline":base,"candidate":candidate,
                    "baseline_ms":a,"candidate_ms":c,"speedup":a/c,
                    "latency_reduction_pct":100*(1-c/a),"saved_ms":a-c,
                    "aa_pct":100*abs(arm[2]-arm[0])/min(arm[0],arm[2])})
                print("PREFILL_MODULE_PAIR",module,rep,paired[-1],flush=True)
        with (DEST/"samples.jsonl").open("w") as f:
            for row in samples:f.write(json.dumps(row)+"\n")
        write(DEST/"pairs.json",paired);write(DEST/"worker_audits.json",audits)
        summary=[]
        for module,base,candidate in EDGES:
            rows=[r for r in paired if r["module"]==module]
            summary.append({"module":module,"baseline":base,"candidate":candidate,
                "baseline_ms":statistics.median(r["baseline_ms"] for r in rows),
                "candidate_ms":statistics.median(r["candidate_ms"] for r in rows),
                "paired_speedup":statistics.median(r["speedup"] for r in rows),
                "latency_reduction_pct":statistics.median(r["latency_reduction_pct"] for r in rows),
                "saved_ms":statistics.median(r["saved_ms"] for r in rows),
                "aa_median_pct":statistics.median(r["aa_pct"] for r in rows),
                "aa_max_pct":max(r["aa_pct"] for r in rows),"pairs":len(rows)})
        with (DEST/"summary.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
        write(DEST/"summary.json",summary)
        provenance={"complete":True,"float_env_policy":"FTZ+DAZ on","mxcsr":FLOAT_ENV.probe().tolist(),
            "question":CFG["question"],"cores":CFG["cores"],
            "batch":1,"length":length,"heads":32,"active_head_owners":32,"workers_created":64,
            "cpu_plan":placement,"capture":str(capture),"capture_sha256":sha(capture),
            "timer":"C++ run_out body: validation, common output zeroing, prepare, consume, dispatch/end synchronization; excludes upstream conv/gate, state reset, Python/C10",
            "cache_policy":("overwrite fixed QKV/activated-gate/beta/prefix buffers before every arm, outside kernel timer" if CFG.get("fresh_inputs_before_arm") else "normal prefill; persistent workers/workspace; identical state reset before every arm"),
            "workspace_growth_main":({k:v-baseline_growth[k] for k,v in counters().items()} if FLOW else counters()["native"]-baseline_growth["native"]),
            "samples":len(samples),"pairs":len(paired),"sampling":"3 A/C/A per direct edge, one process; no dropped samples",
            "source_commit":CFG["source_commit"],
            "sources":{str(p.relative_to(PACKAGE)):sha(p) for p in (
                PACKAGE/"native/prefill_private.cpp",PACKAGE/"native/prefill_core.inc",
                PACKAGE/"native/prefill_ablation.inc",Path(__file__))},
            "binary_sha256":sha(PRIVATE_BUILD/"kda_head_reuse_20261202.so"),
            "torch_version":torch.__version__,"openmp_runtime":CFG.get("openmp_runtime","iomp"),
            "openmp_library_sha256":sha("/opt/.venv/lib/libiomp5.so"),
            "before":before,"after":{"loadavg":Path("/proc/loadavg").read_text().strip(),"unix":time.time()}}
        if FLOW:
            provenance.update(study="flow_value" if FLOW_VALUE else "flow",G_source_sha256=sha(PACKAGE/"native/gpu_baseline.cpp"),
                G_binary_sha256=sha(BUILD/"kda_paper_gpu_v7_audit/kda_paper_gpu_v7_audit.so"),
                G_math="canonical V7; run_out only adds persistent output and C++ body clock",
                G_workspace="unchanged canonical large-array cache; ordinary library scratch construction remains timed",
                prefix_policy="upstream chunk64 FP32 sum excluded, same as existing prefill recurrence boundary",
                G_binding_audit="N audit after G warm call checks common team binding; not a G work-count measurement",
                model_loads=int((BASE_DEST/"load0/status.json").exists()),fresh_inputs_before_arm=bool(CFG.get("fresh_inputs_before_arm")),
                common_incoming_merge=COMMON_MERGE,variants=VARIANTS,
                native_brgemm_per_chunk=3 if COMMON_MERGE else {"N":4,"A":3},
                value_parts={"N":1,"A":1,"V":2} if FLOW_VALUE else {"N":1,"A":1},
                V_policy="private preparation; disjoint RV64 state/value slices; same C/W and owner map; no head-local barriers" if FLOW_VALUE else None,
                input_refresh="persistent buffers, no per-arm tensor/storage creation",
                working_input_storage_ptrs=[x.untyped_storage().data_ptr() for x in FLOW_INPUTS[:5]] if packed is not None else None)
        if SPLIT:
            provenance.update(study="operand_split",prefill_binary_directory=str(PRIVATE_BUILD),
                cache_policy="overwrite fixed QKV/activated-gate/beta buffers before every arm, outside kernel timer",
                variants=VARIANTS,edges=EDGES,model_loads=0,
                input_refresh="persistent QKV/gate/beta buffers, no per-arm tensor/storage creation",
                flag_policy="bit0=register, bit1=operand, bit2=invert incoming merge (legacy merge=operand)",
                working_input_storage_ptrs=[x.untyped_storage().data_ptr() for x in FLOW_INPUTS[:5]])
        if args.isolation_dir:require_live(args.isolation_dir)
        write(DEST/"provenance.json",provenance)
        aggregate.extend(dict(length=length,**r) for r in summary)
        aggregate_samples.extend(samples)
        representatives.extend(dict(length=length,**sorted([r for r in paired if r["module"]==module],key=lambda r:r["speedup"])[1]) for module,_,_ in EDGES)
        print("PREFILL_MODULE_ABLATION_COMPLETE",length,summary,flush=True)

if FLOW_VALUE and not args.functional_only:
    DEST=BASE_DEST
    write(DEST/"summary.json",aggregate)
    write(DEST/"representative_pairs.json",representatives)
    for name,rows in (("summary.csv",aggregate),("representative_pairs.csv",representatives)):
        with (DEST/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    overall=[]
    for L in lengths:
        rows=[r for r in aggregate if r["length"]==L]
        measured={r["variant"] for r in aggregate_samples if r["length"]==L}
        clocks={name:statistics.median(r["cpp_ms"] for r in aggregate_samples if r["length"]==L and r["variant"]==name) for name in VARIANTS if name in measured}
        overall.append({"length":L,"cores":64,**{name+"_ms":clocks[name] for name in VARIANTS},
            **{r["module"]+"_speedup":r["paired_speedup"] for r in rows},
            "aa_max_pct":max(r["aa_max_pct"] for r in rows)})
    with (DEST/"by_length.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(overall[0]));writer.writeheader();writer.writerows(overall)
    write(DEST/"complete.json",{"complete":True,"lengths":lengths,"main_samples":len(aggregate_samples),
        "pairs":len(representatives)*3,"model_loads":int((BASE_DEST/"load0/status.json").exists()),
        "latency_columns":"independent medians of all main calls by variant; speedups from direct pairs",
        "variants":VARIANTS,"edges":EDGES})
    print("PREFILL_FULL_FLOW_COMPLETE",overall,flush=True)
