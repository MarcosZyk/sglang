"""Docker-only quantitative decode runtime diagnosis; production native unchanged."""
from pathlib import Path
import argparse, collections, csv, hashlib, json, os, statistics, subprocess, sys, time
PACKAGE=Path(__file__).resolve().parent.parent
BUILD=PACKAGE/"build/native/decode_cost"
def build():
    assert Path("/.dockerenv").exists()
    import torch
    from torch.utils.cpp_extension import load
    BUILD.mkdir(parents=True,exist_ok=True)
    source=(PACKAGE/"native/decode.cpp").read_text().replace("kda_decode_custom","kda_decode_cost")
    extra=r"""
constexpr int COST_WORKERS=128;
struct alignas(64) CostWorker { int64_t entry,done,tid,cpu; };
struct CostStage {int64_t start,finish;CostWorker workers[COST_WORKERS];};
CostStage cost_stages[3]{};
int cost_n=0;
int64_t cost_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(
 std::chrono::steady_clock::now().time_since_epoch()).count();}
void cost_entry(int stage){int i=omp_get_thread_num();cost_stages[stage].workers[i]={
 cost_ns(),0,syscall(SYS_gettid),sched_getcpu()};}
void cost_done(int stage){cost_stages[stage].workers[omp_get_thread_num()].done=cost_ns();}
void empty_region(){
 cost_n=1;cost_stages[0].start=cost_ns();
 #pragma omp parallel
 {cost_entry(0);cost_done(0);}
 cost_stages[0].finish=cost_ns();
}
at::Tensor cost_report(){
 auto result=at::zeros({3,129,4},at::TensorOptions().dtype(at::kLong));
 auto* ptr=result.data_ptr<int64_t>();
 for(int s=0;s<cost_n;++s){
  ptr[(s*129)*4]=cost_stages[s].start;ptr[(s*129)*4+1]=cost_stages[s].finish;
  ptr[(s*129)*4+2]=omp_get_max_threads();
  for(int i=0;i<omp_get_max_threads();++i){
   auto& w=cost_stages[s].workers[i];int64_t* row=ptr+(s*129+i+1)*4;
   row[0]=w.entry;row[1]=w.done;row[2]=w.tid;row[3]=w.cpu;
  }
 }
 return result;
}
at::Tensor guarded_bmm(const at::Tensor& x,const at::Tensor& w,at::Tensor out){
 #pragma omp parallel
 {
  #pragma omp master
  {at::bmm_out(out,x,w);}
 }
 return out;
}
"""
    source=source.replace("#include <omp.h>","#include <omp.h>\n#include <sched.h>\n#include <unistd.h>\n#include <sys/syscall.h>")
    source=source.replace("constexpr int D=128;","constexpr int D=128;\n"+extra)
    marker=" std::array<double,4> times{};"
    assert source.count(marker)==1
    source=source.replace(marker," cost_n=mode==0?3:1;\n"+marker)
    for begin,end,stage in [
      ("  #pragma omp parallel for schedule(static)\n  for(int job=0;job<B*H;++job)", "  if(profile){times[0]",0),
      ("  #pragma omp parallel for schedule(static)\n  for(int job=0;job<B*H*4;++job)", "  if(profile){times[1]",1),
      ("  #pragma omp parallel for schedule(static)\n  for(int job=0;job<B*H;++job)", "  if(profile)times[2]",2),
      ("  #pragma omp parallel for schedule(static)\n  for(int job=0;job<B*H;++job)", " }\n if(profile)times[3]",0)]:
        start=source.index(begin);stop=source.index(end,start)
        old=source[start:stop]
        body=old.replace("  #pragma omp parallel for schedule(static)",
          f"  cost_stages[{stage}].start=cost_ns();\n  #pragma omp parallel\n  {{cost_entry({stage});\n  #pragma omp for schedule(static) nowait",1)
        source=source[:start]+body+f"  cost_done({stage});}}\n  cost_stages[{stage}].finish=cost_ns();\n"+source[stop:]
    marker="TORCH_LIBRARY(kda_decode_cost,m){"
    source=source.replace(marker,marker+"""
 m.def("empty_region() -> ()");m.impl("empty_region",kda_decode_cost::empty_region);
 m.def("cost_report() -> Tensor");m.impl("cost_report",kda_decode_cost::cost_report);
 m.def("guarded_bmm(Tensor x, Tensor w, Tensor(a!) out) -> Tensor(a!)");
""")
    marker="TORCH_LIBRARY_IMPL(kda_decode_cost,CPU,m){"
    source=source.replace(marker,marker+'\n m.impl("guarded_bmm",kda_decode_cost::guarded_bmm);')
    path=BUILD/"cost.cpp";path.write_text(source)
    os.environ["MAX_JOBS"]="2"
    binary=load(name="decode_cost",sources=[str(path)],build_directory=str(BUILD),
       extra_cflags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp","-ffp-contract=off"],
       extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
    (BUILD/"manifest.json").write_text(json.dumps({
       "production_source_sha256":hashlib.sha256((PACKAGE/"native/decode.cpp").read_bytes()).hexdigest(),
       "diagnostic_source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
       "binary_sha256":hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
       "scope":"Per-worker entry/work/return clocks and empty/guarded BMM controls; diagnostic only"},indent=2)+"\n")
def run(config,dest):
    assert Path("/.dockerenv").exists()
    cfg=json.loads(config.read_text());P=cfg["cores"];dest.mkdir(parents=True,exist_ok=True)
    domains=[range(8,40),range(48,80),range(88,120)]
    cpus=[domains[i%3][i//3] for i in range(P)]
    os.sched_setaffinity(0,cpus)
    assert os.sched_getaffinity(0)==set(cpus)
    selected_runtime=cfg.get("openmp_runtime","gomp")
    from openmp_config import configure,pin
    env=configure(dict(os.environ),cpus,selected_runtime)
    env.update(OMP_NUM_THREADS=str(P),OMP_THREAD_LIMIT=str(P),OMP_PROC_BIND="true",
       OMP_PLACES=",".join("{"+str(c)+"}" for c in cpus),OMP_WAIT_POLICY=cfg["wait_policy"],
       MKL_NUM_THREADS=str(P),OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    if selected_runtime=="iomp" and os.environ.get("AMX_OPENMP_EXEC_READY")!="1":
        env["AMX_OPENMP_EXEC_READY"]="1"
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve()),"--config",str(config),"--dest",str(dest)],env)
    os.environ.clear();os.environ.update(env)
    import torch
    sys.path.insert(0,str(PACKAGE))
    from runtime import decode
    torch.set_num_threads(P);torch.set_num_interop_threads(1)
    if selected_runtime=="iomp":pin(cpus,PACKAGE/"build/native")
    torch.ops.load_library(str(BUILD/"decode_cost.so"));cost=torch.ops.kda_decode_cost
    original_op=decode.OP
    fixture=PACKAGE/cfg["capture"]
    original=torch.load(fixture,weights_only=False)["args"]
    assert original[0].shape==torch.Size([8,12288])
    values=list(original)
    for index in (10,11):values[index]=values[index].clone()
    # Use the exact service BMM shape/strides and persistent outputs.
    gen=torch.Generator().manual_seed(42)
    storage=torch.randn(8,12576,generator=gen,dtype=torch.bfloat16)
    x=storage[:,12320:].view(8,2,128).transpose(0,1)
    w=torch.randn(2,4096,128,generator=gen,dtype=torch.bfloat16).transpose(1,2)
    out=torch.empty(2,8,4096,dtype=torch.bfloat16)
    def bmm(guard):
        if guard:return cost.guarded_bmm(x,w,out)
        return torch.bmm(x,w,out=out)
    bmm(False);ref=out.clone();bmm(True);equal=torch.equal(ref,out)
    error=(ref.float()-out.float()).abs().max().item()
    def native(name,op=original_op):
        decode.OP=op
        return decode.forward(values,name,False)[0]
    # Validate instrumented arithmetic against production from the same states.
    validated={}
    for name in ("Base","FuseRow1"):
        snapshots=[values[i].clone() for i in (10,11)]
        reference=native(name).clone();state_ref=[values[i].clone() for i in (10,11)]
        for i,s in zip((10,11),snapshots):values[i].copy_(s)
        candidate=native(name,cost).clone()
        validated[name]=bool(torch.equal(reference,candidate) and all(
            torch.equal(values[i],r) for i,r in zip((10,11),state_ref)))
        assert validated[name]
    decode.OP=original_op
    def elapsed(fn):
        t=time.perf_counter_ns();fn();return (time.perf_counter_ns()-t)/1000
    cost.empty_region();before=[r[2] for r in cost.cost_report().tolist()[0][1:1+P]]
    bmm(False)
    cost.empty_region();after=[r[2] for r in cost.cost_report().tolist()[0][1:1+P]]
    retention={"before_worker_tids":before,"after_bmm_worker_tids":after,
        "new_workers_after_bmm":len(set(after)-set(before))}
    if selected_runtime=="iomp":assert set(before)==set(after),retention
    rows=[]
    # One interleaved pass, fixed counts. No model, no replicate blocks.
    for name in ("Base","FuseRow1"):
        for i in range(cfg.get("samples",128)+8):
            for kind in ("steady","bmm","guarded_bmm"):
                native(name);native(name) # Explicit steady-team control precondition, outside diagnostic timer.
                start=time.perf_counter_ns()
                bmm_us=0.
                if kind!="steady":bmm_us=elapsed(lambda:bmm(kind=="guarded_bmm"))
                kda_us=elapsed(lambda:native(name))
                combined_us=(time.perf_counter_ns()-start)/1000
                if i>=8:rows.append({"variant":name,"kind":kind,"index":i-8,
                    "bmm_us":bmm_us,"kda_us":kda_us,"combined_us":combined_us})
        print("COST_NATIVE",P,name,flush=True)
    breakdown=[]
    for kind in ("steady","bmm","guarded_bmm"):
        for operation in ("empty","Base","FuseRow1"):
            for i in range(16):
                native("FuseRow1");native("FuseRow1")
                bmm_us=elapsed(lambda:bmm(kind=="guarded_bmm")) if kind!="steady" else 0.
                fn=cost.empty_region if operation=="empty" else lambda:native(operation,cost)
                elapsed_us=elapsed(fn)
                reports=cost.cost_report().tolist()
                stages=[]
                for r in reports:
                    if r[0][0]==0:continue
                    workers=r[1:1+P];t0,t1=r[0][:2]
                    assert len({z[2] for z in workers})==P
                    assert [z[3] for z in workers]==cpus
                    entries=[z[0] for z in workers];done=[z[1] for z in workers]
                    work=[(z[1]-z[0])/1000 for z in workers]
                    stages.append({"parallel_us":(t1-t0)/1000,
                        "latest_entry_us":(max(entries)-t0)/1000,
                        "entry_skew_us":(max(entries)-min(entries))/1000,
                        "max_worker_work_us":max(work),"mean_worker_work_us":statistics.mean(work),
                        "after_last_worker_us":(t1-max(done))/1000,
                        "latest_done_us":(max(done)-t0)/1000,
                        "worker_tids":[z[2] for z in workers],
                        "workers":[{"entry_us":(z[0]-t0)/1000,"done_us":(z[1]-t0)/1000,
                            "work_us":(z[1]-z[0])/1000} for z in workers]})
                breakdown.append({"kind":kind,"operation":operation,"index":i,
                    "bmm_us":bmm_us,"elapsed_us":elapsed_us,"stages":stages})
    with (dest/"samples.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"))+"\n")
    with (dest/"breakdown.jsonl").open("w") as f:
        for r in breakdown:f.write(json.dumps(r,separators=(",",":"))+"\n")
    summary=[]
    for name in ("Base","FuseRow1"):
        for kind in ("steady","bmm","guarded_bmm"):
            selected=[r for r in rows if r["variant"]==name and r["kind"]==kind]
            summary.append({"variant":name,"kind":kind,"samples":len(selected),**{
                field:{"mean":statistics.mean(r[field] for r in selected),
                    "median":statistics.median(r[field] for r in selected)}
                for field in ("bmm_us","kda_us","combined_us")}})
    status={"complete":True,"config":cfg,"model_loads":0,"scope":"Hot captured-input causal microdiagnosis; not a paper table",
        "worker_retention":retention,"openmp_runtime":selected_runtime,
        "preloaded_library_sha256":hashlib.sha256(Path(env["LD_PRELOAD"]).read_bytes()).hexdigest() if env["LD_PRELOAD"] else None,
        "summary":summary,"guarded_bmm_bitwise":equal,"guarded_bmm_max_abs_error":error,
        "diagnostic_math_bitwise":validated,"worker_cpu_order":cpus,
        "torch_version":torch.__version__,
        "omp_environment":{k:v for k,v in os.environ.items() if k.startswith(("OMP_","MKL_","OPENBLAS_"))},
        "mapped_openmp_libraries":sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if "libgomp" in line or "libomp." in line or "libiomp" in line}),
        "fixture_sha256":hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "manifest":json.loads((BUILD/"manifest.json").read_text()),
        "production_binary_sha256":hashlib.sha256((PACKAGE/"build/native/kda_decode_custom_20261202/kda_decode_custom_20261202.so").read_bytes()).hexdigest()}
    (dest/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status["summary"],indent=2),flush=True)
def install():
    """Record only Layer1; transfer native clocks after the model timer stops."""
    import torch
    from runtime import decode,serving
    from sglang.srt.layers.linear import ColumnParallelBatchedLinear
    torch.ops.load_library(str(BUILD/"decode_cost.so"));cost=torch.ops.kda_decode_cost
    stock=decode.OP
    decode.CONFIGS["FuseRow1GuardedBmm"]=(2,0,1)
    class Probe:
        def pack(self,*args):return stock.pack(*args)
        def forward(self,*args):
            row=serving._LAYER.get()
            active=row is not None and row["mode"]=="DECODE"
            if active:cost.reset_cpp_clocks(True)
            start=time.perf_counter_ns()
            result=(cost if active else stock).forward(*args)
            if active:
                row["cost_native_us"]=(time.perf_counter_ns()-start)/1000
                row["cost_pending"]=True
            return result
    decode.OP=Probe()
    old_bmm=ColumnParallelBatchedLinear.forward
    def bmm(self,x):
        row=serving._LAYER.get()
        active=row is not None and row["mode"]=="DECODE"
        if not active:return old_bmm(self,x)
        guarded=serving.control()["variant"]=="FuseRow1GuardedBmm"
        if guarded:
            # Reuse an output of the same shape; never allocate in a timed main step.
            shape=(x.size(0),x.size(1),self.weight.size(1))
            buffer=getattr(self,"_decode_cost_output",None)
            if buffer is None or tuple(buffer.shape)!=shape:
                self._decode_cost_output=torch.empty(shape,dtype=x.dtype,device=x.device)
            start=time.perf_counter_ns()
            result=cost.guarded_bmm(x,self.weight.transpose(-1,-2),self._decode_cost_output)
        else:
            start=time.perf_counter_ns();result=old_bmm(self,x)
        row["gate_bmm_us"]=(time.perf_counter_ns()-start)/1000
        row["gate_bmm_guarded"]=guarded
        row["gate_bmm_shape"]=[list(x.shape),list(self.weight.transpose(-1,-2).shape)]
        row["gate_bmm_stride"]=[list(x.stride()),list(self.weight.transpose(-1,-2).stride())]
        return result
    ColumnParallelBatchedLinear.forward=bmm
    old_append=serving.append
    def append(path,row):
        if path==serving.TRACE and row.pop("cost_pending",False):
            value,n=cost.read_cpp_clock(0)
            assert n==1,n
            row["cost_cpp_us"]=value*1000
            row["cost_report"]=cost.cost_report().tolist()
        old_append(path,row)
    serving.append=append

def summarize(runs,out,service80_run=None):
    assert Path("/.dockerenv").exists()
    os.sched_setaffinity(0,{118})
    def read(p):return json.loads(p.read_text())
    def lines(p):return [json.loads(x) for x in p.read_text().splitlines()]
    runtime=read(runs/"p48/status.json").get("openmp_runtime","gomp")
    result={"scope":"Quantitative runtime validation; not paper scaling replacement","openmp_runtime":runtime,"micro":{},"service":{}}
    for P in (48,64,80):
        d=runs/("p"+str(P));status=read(d/"status.json")
        assert status["complete"] and all(status["diagnostic_math_bitwise"].values())
        restored=read(d/"isolation/restored.json");assert restored["complete"] and not restored["errors"]
        rows=lines(d/"breakdown.jsonl");groups=[]
        if runtime=="iomp":
            assert status["worker_retention"]["new_workers_after_bmm"]==0
            retained=set(status["worker_retention"]["before_worker_tids"])
            assert all(set(s["worker_tids"])==retained for r in rows for s in r["stages"])
        for kind in ("steady","bmm","guarded_bmm"):
            for op in ("empty","Base","FuseRow1"):
                selected=[r for r in rows if r["kind"]==kind and r["operation"]==op]
                stages=[]
                for i in range(len(selected[0]["stages"])):
                    stages.append({k:statistics.mean(r["stages"][i][k] for r in selected)
                       for k in ("parallel_us","latest_entry_us","entry_skew_us","max_worker_work_us",
                          "mean_worker_work_us","after_last_worker_us","latest_done_us")})
                groups.append({"kind":kind,"operation":op,
                    "elapsed_us":statistics.mean(r["elapsed_us"] for r in selected),"stages":stages})
        result["micro"][str(P)]={"summary":status["summary"],"breakdown":groups,
            "guarded_bmm_bitwise":status["guarded_bmm_bitwise"],
            "guarded_bmm_max_abs_error":status["guarded_bmm_max_abs_error"],
            "diagnostic_math_bitwise":status["diagnostic_math_bitwise"],
            "production_binary_sha256":status["production_binary_sha256"],
            "isolation_restored":restored["complete"],
            "worker_retention":status.get("worker_retention"),
            "openmp_runtime":status.get("openmp_runtime","gomp"),
            "preloaded_library_sha256":status.get("preloaded_library_sha256"),
            "worker_cpu_order":status["worker_cpu_order"]}
        if P==64:continue # Existing P64 service reference plus this micro control is sufficient.
        d=runs/(service80_run if P==80 and service80_run else "service"+str(P));status=read(d/"load0/status.json")
        assert status["complete"] and status["server_exited"]
        restored=read(d/"isolation/restored.json");assert restored["complete"] and not restored["errors"]
        rows=[r for r in lines(d/"load0/layer_trace.jsonl") if r["control"]["phase"]=="main" and r["mode"]=="DECODE"]
        assert len(rows)==189 and all(r["batch_size"]==8 and r["tokens"]==8 for r in rows)
        groups={}
        variants=status["config"]["jobs"][0]["contrast"]
        domains=[range(8,40),range(48,80),range(88,120)]
        cpus=[domains[i%3][i//3] for i in range(P)]
        stable_tids=None;tid_changes=0
        for row in rows:
            for raw in row["cost_report"]:
                if raw[0][0]==0:continue
                workers=raw[1:1+P];tids={w[2] for w in workers}
                assert len(tids)==P and [w[3] for w in workers]==cpus
                if stable_tids is None:stable_tids=tids
                tid_changes+=len(tids-stable_tids)
                if runtime=="iomp":assert tids==stable_tids
        for variant in variants:
            selected=[r for r in rows if r["control"]["variant"]==variant]
            assert len(selected)==(126 if variant==variants[0] else 63)
            costs=[];per_stage=[]
            for r in selected:
                stages=[]
                for raw in r["cost_report"]:
                    if raw[0][0]==0:continue
                    t0,t1=raw[0][:2];workers=raw[1:1+P]
                    latest_entry=max(w[0] for w in workers);latest_done=max(w[1] for w in workers)
                    stages.append({"parallel_us":(t1-t0)/1000,
                        "latest_entry_us":(latest_entry-t0)/1000,
                        "tail_after_latest_entry_us":(latest_done-latest_entry)/1000,
                        "after_last_worker_us":(t1-latest_done)/1000,
                        "max_worker_work_us":max((w[1]-w[0])/1000 for w in workers)})
                assert len(stages)==(3 if variant=="Base" else 1)
                per_stage.append(stages)
                phase=sum(s["parallel_us"] for s in stages)
                native=r["cost_native_us"];operator=r["operator_ms"]*1000
                costs.append({"operator_us":operator,"native_us":native,"parallel_us":phase,
                   "latest_entry_us":stages[0]["latest_entry_us"],
                   "tail_after_latest_entry_us":sum(s["tail_after_latest_entry_us"] for s in stages),
                   "after_last_worker_us":sum(s["after_last_worker_us"] for s in stages),
                   "max_worker_work_us":max(s["max_worker_work_us"] for s in stages),
                   "native_outside_parallel_us":native-phase,
                   "outside_native_us":operator-native,"bmm_us":r["gate_bmm_us"],
                   "bmm_plus_operator_us":r["gate_bmm_us"]+operator})
            groups[variant]={"steps":len(selected),
                "mean":{k:statistics.mean(r[k] for r in costs) for k in costs[0]},
                "median":{k:statistics.median(r[k] for r in costs) for k in costs[0]},
                "stages_mean":[{k:statistics.mean(s[i][k] for s in per_stage)
                    for k in per_stage[0][i]} for i in range(len(per_stage[0]))]}
        audits=lines(d/"isolation/audits.jsonl")
        result["service"][str(P)]={"groups":groups,
            "outside_userspace_overlap_max":max(len(r["outside_userspace_overlap"]) for r in audits),
            "input_sha256":status["input_sha256"],"output_sha256":status["output_sha256"],
            "openmp_runtime":status.get("openmp_runtime","gomp"),
            "openmp_library_sha256":status.get("openmp_library_sha256"),
            "worker_tid_changes_from_first_main_stage":tid_changes,
            "all_worker_cpus_match":True,"server_exited":status["server_exited"],
            "paired":read(d/"load0/paired.json"),"isolation_restored":restored["complete"],
            "native_receipt":status["native_receipt"],"source_sha256":status["source_sha256"]}
    if runtime=="iomp":
        reference=read(PACKAGE/"results/decode_overhead_20261208/summary.json")
        comparisons=[]
        for scope in ("micro","service"):
            for P,current in result[scope].items():
                if scope=="micro":
                    cur=next(r for r in current["summary"] if r["variant"]=="FuseRow1" and r["kind"]=="bmm")
                    prev=next(r for r in reference[scope][P]["summary"] if r["variant"]=="FuseRow1" and r["kind"]=="bmm")
                    old={k:prev[k]["mean"] for k in ("kda_us","bmm_us","combined_us")}
                    new={k:cur[k]["mean"] for k in old}
                else:
                    assert current["input_sha256"]==reference[scope][P]["input_sha256"]
                    assert current["output_sha256"]==reference[scope][P]["output_sha256"]
                    current["cross_runtime_input_and_output_token_ids_equal"]=True
                    keys=("operator_us","bmm_us","bmm_plus_operator_us")
                    old={k:reference[scope][P]["groups"]["FuseRow1"]["mean"][k] for k in keys}
                    new={k:current["groups"]["FuseRow1"]["mean"][k] for k in keys}
                comparisons.append({"scope":scope,"cores":int(P),
                    "comparison":"Independent processes; common runtime repair, not algorithm gain",
                    "old_gomp":old,"new_iomp":new,
                    "latency_reduction_pct":{k:100*(old[k]-new[k])/old[k] for k in old}})
        result["runtime_comparisons"]=comparisons
        with Path(out).with_name("runtime_comparison.csv").open("w") as f:
            writer=csv.writer(f);writer.writerow(("scope","cores","metric","gomp_mean_us","iomp_mean_us","latency_reduction_pct","comparison"))
            for row in comparisons:
                for key,old in row["old_gomp"].items():
                    writer.writerow((row["scope"],row["cores"],key,old,row["new_iomp"][key],
                        row["latency_reduction_pct"][key],row["comparison"]))
    Path(out).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({P:r["groups"] for P,r in result["service"].items()},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--build",action="store_true")
    p.add_argument("--config",type=Path);p.add_argument("--dest",type=Path)
    p.add_argument("--summarize",type=Path);p.add_argument("--out",type=Path)
    p.add_argument("--service80-run",help="Explicit run directory name when setup failed before any model/sample");a=p.parse_args()
    if a.build:build()
    elif a.summarize:summarize(a.summarize,a.out,a.service80_run)
    else:run(a.config,a.dest)
