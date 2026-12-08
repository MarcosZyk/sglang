"""Captured-input C++ critical-path diagnosis; Docker only, production unchanged."""
from pathlib import Path
import argparse,csv,hashlib,json,os,statistics,sys
PACKAGE=Path(__file__).resolve().parent.parent

def build_controls():
    assert Path("/.dockerenv").exists()
    import subprocess
    folder=PACKAGE/"build/native/decode_workload_controls";folder.mkdir(parents=True,exist_ok=True)
    source=folder/"controls.cpp";binary=folder/"controls.so"
    source.write_text(r"""#include <immintrin.h>
#include <cstdint>
extern "C" void flush_state(void* pointer,int64_t bytes){
 auto* p=static_cast<char*>(pointer);
 for(int64_t i=0;i<bytes;i+=64)_mm_clflushopt(p+i);
 _mm_sfence();
}
""")
    subprocess.run(["c++","-shared","-fPIC","-O3","-march=native",str(source),"-o",str(binary)],check=True)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    (folder/"manifest.json").write_text(json.dumps({"source_sha256":sha(source),"binary_sha256":sha(binary),
        "scope":"CLFLUSHOPT+SFENCE over owned contiguous FP32 recurrent state, outside all measured clocks"},indent=2)+"\n")

def run(config,dest):
    assert Path("/.dockerenv").exists()
    cfg=json.loads(config.read_text());P=cfg["cores"];assert P in (32,48,64)
    cpus=[(list(range(8,40)),list(range(48,80)),list(range(88,120)))[i%3][i//3] for i in range(P)]
    os.sched_setaffinity(0,cpus)
    from openmp_config import configure,pin
    env=configure(dict(os.environ),cpus,cfg["openmp_runtime"])
    env.update(OMP_NUM_THREADS=str(P),OMP_THREAD_LIMIT=str(P),MKL_NUM_THREADS=str(P),
        OMP_WAIT_POLICY=cfg["wait_policy"],OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    if os.environ.get("AMX_OPENMP_EXEC_READY")!="1":
        env["AMX_OPENMP_EXEC_READY"]="1"
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),"--config",str(config),"--dest",str(dest)],env)
    os.environ.clear();os.environ.update(env)
    import torch
    sys.path.insert(0,str(PACKAGE))
    from runtime import decode
    from diagnose_decode_cost import BUILD
    torch.set_num_threads(P);torch.set_num_interop_threads(1);pin(cpus,PACKAGE/"build/native")
    torch.ops.load_library(str(BUILD/"decode_cost.so"));probe=torch.ops.kda_decode_cost;production=decode.OP
    original=torch.load(PACKAGE/cfg["capture"],weights_only=False)["args"]
    assert original[0].shape==(8,12288)
    active=original[12].long();assert active.unique().numel()==8
    conditions=cfg.get("conditions",["steady","bmm"])
    assert conditions and all(c in ("steady","bmm","cold_state") for c in conditions)
    control=None
    if "cold_state" in conditions:
        import ctypes
        control=ctypes.CDLL(str(PACKAGE/"build/native/decode_workload_controls/controls.so"))
        control.flush_state.argtypes=[ctypes.c_void_p,ctypes.c_int64]
    dest.mkdir(parents=True,exist_ok=True)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    records=[];validation=[];worker_identity=None
    for B in cfg["batches"]:
        assert B in (2,8,16)
        selection=torch.arange(B)%8;values=list(original)
        for i in range(4):values[i]=original[i].index_select(0,selection)
        for i in (10,11):values[i]=original[i].index_select(0,active.index_select(0,selection)).clone()
        values[12]=torch.arange(B,dtype=torch.int64)
        gen=torch.Generator().manual_seed(42)
        storage=torch.randn(B,12576,generator=gen,dtype=torch.bfloat16)
        bx=storage[:,12320:].view(B,2,128).transpose(0,1)
        bw=torch.randn(2,4096,128,generator=gen,dtype=torch.bfloat16).transpose(1,2)
        bo=torch.empty(2,B,4096,dtype=torch.bfloat16)
        def bmm():torch.bmm(bx,bw,out=bo)
        def flush():
            assert values[11].is_contiguous()
            control.flush_state(values[11].data_ptr(),values[11].numel()*values[11].element_size())
        def call(op,name,timed=False):
            decode.OP=op;op.reset_cpp_clocks(timed)
            out,timing=decode.forward(values,name,False);assert timing is None
            if not timed:return out
            elapsed,n=op.read_cpp_clock(0);assert elapsed>0 and n==1
            op.reset_cpp_clocks(False)
            return elapsed*1000
        def stages():
            result=[]
            for i,block in enumerate(probe.cost_report().tolist()):
                if not block[0][0]:continue
                t0,t1,n,_=block[0];assert n==P
                workers=block[1:1+P]
                assert [w[3] for w in workers]==cpus and len({w[2] for w in workers})==P
                critical=max(range(P),key=lambda k:workers[k][1]);w=workers[critical]
                result.append({"stage":i,"region_us":(t1-t0)/1000,
                    "critical_entry_us":(w[0]-t0)/1000,"critical_work_us":(w[1]-w[0])/1000,
                    "tail_us":(t1-w[1])/1000,"critical_worker":critical,
                    "latest_entry_us":(max(v[0] for v in workers)-t0)/1000,
                    "mean_work_us":statistics.mean((v[1]-v[0])/1000 for v in workers),
                    "workers":[{"entry_us":(v[0]-t0)/1000,"work_us":(v[1]-v[0])/1000,
                        "done_us":(v[1]-t0)/1000,"tid":v[2],"cpu":v[3]} for v in workers]})
            return result
        for name in ("Base","FuseRow1"):
            snapshots=[values[i].clone() for i in (10,11)]
            reference=call(production,name).clone();ref_state=[values[i].clone() for i in (10,11)]
            for i,x in zip((10,11),snapshots):values[i].copy_(x)
            if control is not None:flush()
            candidate=call(probe,name).clone()
            equal=[torch.equal(reference,candidate)]+[torch.equal(values[i],x) for i,x in zip((10,11),ref_state)]
            assert all(equal)
            validation.append({"batch":B,"variant":name,"output_conv_state_recurrent_state_bitwise":equal})
        before=dict(decode.COUNTERS)
        probe.empty_region();ids=[w["tid"] for w in stages()[0]["workers"]]
        bmm();probe.empty_region();after_ids=[w["tid"] for w in stages()[0]["workers"]]
        assert ids==after_ids
        if worker_identity is None:worker_identity=ids
        else:assert ids==worker_identity
        for index in range(int(cfg["samples"])+8):
            for name in ("Base","FuseRow1"):
                for condition in conditions:
                    for label,op in (("production",production),("probe",probe)):
                        call(production,name);call(production,name)
                        if condition!="steady":bmm()
                        if condition=="cold_state":flush()
                        elapsed=call(op,name,True)
                        costs=stages() if label=="probe" else []
                        if index>=8:records.append({"cores":P,"batch":B,"variant":name,"condition":condition,
                            "implementation":label,"sample":index-8,"cpp_us":elapsed,"stages":costs})
                    call(production,name);call(production,name)
                    if condition!="steady":bmm()
                    if condition=="cold_state":flush()
                    probe.empty_region();costs=stages()
                    if index>=8:records.append({"cores":P,"batch":B,"variant":name,"condition":condition,
                        "implementation":"empty","sample":index-8,"cpp_us":costs[0]["region_us"],"stages":costs})
        assert before==decode.COUNTERS
        print("WORKLOAD_MICRO_COMPLETE",P,B,flush=True)
    with (dest/"samples.jsonl").open("w") as f:
        for r in records:f.write(json.dumps(r,separators=(",",":"))+"\n")
    summary=[]
    for B in cfg["batches"]:
        for name in ("Base","FuseRow1"):
            for condition in conditions:
                for implementation in ("production","probe","empty"):
                    rows=[r for r in records if (r["batch"],r["variant"],r["condition"],r["implementation"])==(B,name,condition,implementation)]
                    assert len(rows)==cfg["samples"]
                    means=[]
                    for r in rows:
                        ss=r["stages"];region=sum(z["region_us"] for z in ss)
                        means.append({"cpp_us":r["cpp_us"],"regions_us":region,
                            "critical_work_us":sum(z["critical_work_us"] for z in ss),
                            "critical_entry_us":sum(z["critical_entry_us"] for z in ss),
                            "tail_us":sum(z["tail_us"] for z in ss),
                            "cpp_outside_regions_us":r["cpp_us"]-region if ss else 0})
                    summary.append({"cores":P,"batch":B,"variant":name,"condition":condition,
                        "implementation":implementation,"samples":len(rows),
                        **{k:statistics.mean(r[k] for r in means) for k in means[0]}})
    with (dest/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    status={"complete":True,"config":cfg,"model_loads":0,"scope":"Hot captured-input C++ diagnostic; not a paper service result",
        "sample_count":len(records),"summary":summary,"numeric_checks":validation,
        "workspace_growth_zero":True,"worker_cpu_order":cpus,"worker_tids":worker_identity,
        "new_workers_after_bmm":0,"capture_sha256":sha(PACKAGE/cfg["capture"]),
        "production_source_sha256":sha(PACKAGE/"native/decode.cpp"),
        "production_binary_sha256":sha(PACKAGE/"build/native/kda_decode_custom_20261202/kda_decode_custom_20261202.so"),
        "probe_manifest":json.loads((BUILD/"manifest.json").read_text()),
        "source_sha256":sha(Path(__file__)),"openmp_sha256":sha(Path(env["LD_PRELOAD"])),
        "flush_control_manifest":json.loads((PACKAGE/"build/native/decode_workload_controls/manifest.json").read_text()) if control is not None else None,
        "no_phase_or_head_timers":True,"critical_path_identity":"region=entry of last finisher+that worker work+join tail"}
    (dest/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    print("WORKLOAD_DIAGNOSTIC_COMPLETE",P,len(records),flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--config",type=Path)
    parser.add_argument("--dest",type=Path);parser.add_argument("--build-controls",action="store_true")
    args=parser.parse_args()
    if args.build_controls:build_controls()
    elif args.config and args.dest:run(args.config,args.dest)
    else:parser.error("--config and --dest required for diagnosis")
