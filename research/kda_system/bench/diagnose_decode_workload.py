"""Captured-input C++ critical-path diagnosis; Docker only, production unchanged."""
from pathlib import Path
import argparse,csv,hashlib,json,os,statistics,sys,time
PACKAGE=Path(__file__).resolve().parent.parent

def build_controls():
    assert Path("/.dockerenv").exists()
    from decode_cache import build
    build()

def run(config,dest):
    assert Path("/.dockerenv").exists()
    cfg=json.loads(config.read_text());P=cfg["cores"];assert P in (32,48,64,80)
    from cpu_plan import plan,static_group_jobs
    placement=plan(P,cfg.get("worker_order","clustered"));cpus=placement["worker_cpus"]
    assert os.environ.get("AMX_BENCH_WORKER_ORDER",placement["worker_order"])==placement["worker_order"]
    os.sched_setaffinity(0,cpus)
    from openmp_config import configure,pin
    env=configure(dict(os.environ),cpus,cfg["openmp_runtime"],cfg.get("barrier_pattern"),cfg.get("hot_team_mode",0),cfg.get("hot_team_levels",1))
    if cfg.get("record_runtime_settings"):env["KMP_SETTINGS"]="TRUE"
    if cfg.get("trace_openmp"):
        from trace_openmp import BUILD as TRACE_BUILD
        env.update(OMP_TOOL="enabled",OMP_TOOL_LIBRARIES=str(TRACE_BUILD/"trace.so"))
    if "gomp_spincount" in cfg:env["GOMP_SPINCOUNT"]=str(cfg["gomp_spincount"])
    limit=cfg.get("thread_limit",P);assert limit in (P,2*P)
    env.update(OMP_NUM_THREADS=str(P),OMP_THREAD_LIMIT=str(limit),MKL_NUM_THREADS=str(P),
        OMP_WAIT_POLICY=cfg["wait_policy"],OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
        OMP_PROC_BIND="true",OMP_PLACES=",".join("{"+str(c)+"}" for c in cpus),OMP_MAX_ACTIVE_LEVELS="1")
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
    conditions=cfg.get("conditions",["cold_all"])
    assert conditions==["cold_all"],"New decode performance runs require all-data cold cache"
    from decode_cache import build as build_cache_control,ColdDecodeCache
    build_cache_control();decode.BEFORE_KERNEL=ColdDecodeCache()
    dest.mkdir(parents=True,exist_ok=True)
    if cfg.get("trace_openmp"):
        (dest/"torch_parallel_info.txt").write_text(torch.__config__.parallel_info())
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    records=[];validation=[];worker_identity=None;empty_controls=[]
    for B in cfg["batches"]:
        assert B in (1,2,4,8,16)
        selection=torch.arange(B)%8;values=list(original)
        for i in range(4):values[i]=original[i].index_select(0,selection)
        for i in (10,11):values[i]=original[i].index_select(0,active.index_select(0,selection)).clone()
        values[12]=torch.arange(B,dtype=torch.int64)
        gen=torch.Generator().manual_seed(42)
        storage=torch.randn(B,12576,generator=gen,dtype=torch.bfloat16)
        bx=storage[:,12320:].view(B,2,128).transpose(0,1)
        bw=torch.randn(2,4096,128,generator=gen,dtype=torch.bfloat16).transpose(1,2)
        bo=torch.empty(2,B,4096,dtype=torch.bfloat16)
        torch_bmm=lambda:torch.bmm(bx,bw,out=bo)
        fixed_bmm=None
        if cfg.get("fixed_projection"):
            torch.ops.load_library(str(PACKAGE/"build/native/kda_gate_projection/kda_gate_projection.so"))
            gate=torch.ops.kda_gate_projection;gp=gate.pack(bw.transpose(1,2).contiguous())
            torch_bmm();expected_bmm=bo.clone();gate.forward(bx,gp,bo)
            assert torch.equal(expected_bmm,bo)
            fixed_bmm=lambda:gate.forward(bx,gp,bo)
        bmm=fixed_bmm if fixed_bmm is not None else torch_bmm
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
            candidate=call(probe,name).clone()
            equal=[torch.equal(reference,candidate)]+[torch.equal(values[i],x) for i,x in zip((10,11),ref_state)]
            assert all(equal)
            validation.append({"batch":B,"variant":name,"output_conv_state_recurrent_state_bitwise":equal})
        before=dict(decode.COUNTERS)
        probe.empty_region();ids=[w["tid"] for w in stages()[0]["workers"]]
        os_threads_before={int(p.name) for p in Path("/proc/self/task").iterdir()}
        bmm();probe.empty_region();after_ids=[w["tid"] for w in stages()[0]["workers"]]
        os_threads_after={int(p.name) for p in Path("/proc/self/task").iterdir()}
        assert os_threads_before==os_threads_after,"BMM introduced additional OS workers"
        assert ids==after_ids
        if worker_identity is None:worker_identity=ids
        else:assert ids==worker_identity
        for index in range(int(cfg["samples"])+8):
            for name in ("Base","FuseRow1"):
                for condition in conditions:
                    for label,op in (("production",production),("probe",probe)):
                        bmm_start=time.perf_counter_ns();bmm();bmm_us=(time.perf_counter_ns()-bmm_start)/1000
                        elapsed=call(op,name,True)
                        costs=stages() if label=="probe" else []
                        if index>=8:records.append({"cores":P,"batch":B,"variant":name,"condition":condition,
                            "implementation":label,"sample":index-8,"cpp_us":elapsed,"stages":costs,
                            "decode_cache":dict(decode.BEFORE_KERNEL.last),"bmm_us":bmm_us,
                            "bmm_plus_cpp_us":bmm_us+elapsed})
                    bmm()
                    probe.empty_region();costs=stages()
                    if index>=8:records.append({"cores":P,"batch":B,"variant":name,"condition":condition,
                        "implementation":"empty","sample":index-8,"cpp_us":costs[0]["region_us"],"stages":costs})
        for index in range(int(cfg["samples"])+8):
            for condition in ("steady","bmm"):
                if condition=="bmm":bmm()
                probe.empty_region()
                if index>=8:empty_controls.append({"cores":P,"batch":B,"condition":condition,
                    "sample":index-8,"stages":stages()})
        assert before==decode.COUNTERS
        assert all(os.sched_getaffinity(tid)=={cpu} for tid,cpu in zip(worker_identity,cpus))
        if cfg.get("projection_comparison"):
            controls=[]
            for index in range(16):
                for name in ("Base","FuseRow1"):
                    for label,fn in (("onednn",torch_bmm),("fixed",fixed_bmm)):
                        start=time.perf_counter_ns();fn();projection_us=(time.perf_counter_ns()-start)/1000
                        elapsed=call(production,name,True)
                        controls.append({"batch":B,"variant":name,"projection":label,
                            "sample":index,"projection_us":projection_us,"cpp_us":elapsed,
                            "projection_plus_cpp_us":projection_us+elapsed})
            (dest/f"projection_comparison_b{B}.json").write_text(json.dumps(controls,indent=2)+"\n")
        if cfg.get("trace_openmp"):
            from trace_openmp import Trace
            trace=Trace();team_records=[]
            if cfg.get("separate_team"):
                probe.bind_isolated(torch.tensor(cpus,dtype=torch.int64))
            for repeat in range(4):
                for label,fn in (("bmm",bmm),("empty_after_bmm",probe.empty_region),
                                 ("empty_steady",probe.empty_region)):
                    trace.start();fn();regions=trace.stop()
                    team_records.append({"batch":B,"repeat":repeat,"label":label,"regions":regions})
            if cfg.get("separate_team"):
                for repeat in range(24):
                    for label,fn in (("bmm_for_isolated",bmm),("isolated_after_bmm",probe.isolated_empty),
                                     ("isolated_steady",probe.isolated_empty)):
                        trace.start();fn();regions=trace.stop()
                        team_records.append({"batch":B,"repeat":repeat,"label":label,"regions":regions})
            (dest/f"teams_b{B}.json").write_text(json.dumps(team_records,indent=2)+"\n")
            def cpu_ticks():
                result={}
                for task in Path("/proc/self/task").iterdir():
                    fields=(task/"stat").read_text().rsplit(")",1)[1].split()
                    result[int(task.name)]={"state":fields[0],"ticks":int(fields[11])+int(fields[12])}
                return result
            tick_before=cpu_ticks();time.sleep(.5);tick_after=cpu_ticks()
            (dest/"idle_thread_cpu.json").write_text(json.dumps([
                {"tid":tid,"ompt_registered":tid in trace.threads(),"state_before":row["state"],
                 "state_after":tick_after[tid]["state"],"cpu_ticks_over_500ms":tick_after[tid]["ticks"]-row["ticks"]}
                for tid,row in tick_before.items()],indent=2)+"\n")
            (dest/"ompt_thread_ids.json").write_text(json.dumps(trace.threads())+"\n")
            (dest/"loaded_openmp_maps.txt").write_text("\n".join(x for x in Path("/proc/self/maps").read_text().splitlines() if "omp" in x or "mkl" in x))
            (dest/"thread_inventory.json").write_text(json.dumps([
                {"tid":int(p.name),"name":(p/"comm").read_text().strip(),
                 "affinity":sorted(os.sched_getaffinity(int(p.name))),
                 "wait_channel":(p/"wchan").read_text().strip()}
                for p in Path("/proc/self/task").iterdir()],indent=2)+"\n")
        print("WORKLOAD_MICRO_COMPLETE",P,B,flush=True)
    with (dest/"samples.jsonl").open("w") as f:
        for r in records:f.write(json.dumps(r,separators=(",",":"))+"\n")
    with (dest/"empty_controls.jsonl").open("w") as f:
        for r in empty_controls:f.write(json.dumps(r,separators=(",",":"))+"\n")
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
                        means.append({"cpp_us":r["cpp_us"],"bmm_us":r.get("bmm_us",0),
                            "bmm_plus_cpp_us":r.get("bmm_plus_cpp_us",0),"regions_us":region,
                            "critical_work_us":sum(z["critical_work_us"] for z in ss),
                            "critical_entry_us":sum(z["critical_entry_us"] for z in ss),
                            "tail_us":sum(z["tail_us"] for z in ss),
                            "cpp_outside_regions_us":r["cpp_us"]-region if ss else 0})
                    summary.append({"cores":P,"batch":B,"variant":name,"condition":condition,
                        "implementation":implementation,"samples":len(rows),
                        **{k:statistics.mean(r[k] for r in means) for k in means[0]}})
    with (dest/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    status={"complete":True,"config":cfg,"model_loads":0,"scope":"All-data cold captured-input C++ diagnostic; not a paper service result","cache_policy":"cold_all",
        "sample_count":len(records),"summary":summary,"numeric_checks":validation,
        "workspace_growth_zero":True,"cpu_plan":placement,"static_head_jobs_by_group":static_group_jobs(32*cfg["batches"][0],cpus),
        "barrier_pattern":cfg.get("barrier_pattern","hyper"),"worker_cpu_order":cpus,"worker_tids":worker_identity,
        "worker_single_cpu_affinity":True,"empty_control_samples":len(empty_controls),
        "hot_team_mode":cfg.get("hot_team_mode",0),"thread_limit":limit,"os_thread_count":len(os_threads_after),
        "os_thread_ids_preserved_after_bmm":True,
        "new_workers_after_bmm":0,"capture_sha256":sha(PACKAGE/cfg["capture"]),
        "production_source_sha256":sha(PACKAGE/"native/decode.cpp"),
        "production_binary_sha256":sha(PACKAGE/"build/native/kda_decode_custom_20261202/kda_decode_custom_20261202.so"),
        "probe_manifest":json.loads((BUILD/"manifest.json").read_text()),
        "source_sha256":sha(Path(__file__)),"openmp_sha256":sha(Path(env["LD_PRELOAD"])),
        "flush_control_manifest":decode.BEFORE_KERNEL.manifest,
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
