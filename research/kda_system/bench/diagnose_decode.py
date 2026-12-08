"""Targeted decode task audit and live thread sampler; Docker only."""
from pathlib import Path
import argparse, collections, hashlib, json, os, signal, sys, time
PACKAGE = Path(__file__).resolve().parent.parent
AUDIT = PACKAGE/"build/native/decode_task_audit"
def build():
    assert Path("/.dockerenv").exists()
    import torch
    from torch.utils.cpp_extension import load
    AUDIT.mkdir(parents=True,exist_ok=True)
    text=(PACKAGE/"native/decode.cpp").read_text().replace("kda_decode_custom","kda_decode_task_audit")
    text=text.replace("#include <omp.h>","#include <omp.h>\n#include <sched.h>\n#include <unistd.h>\n#include <sys/syscall.h>")
    marker="constexpr int D=128;"
    extra=r"""
bool audit_enabled=false;
int64_t task_rows[512][6]{};
at::Tensor task_audit(bool reset) {
 if(reset){audit_enabled=true;for(auto& row:task_rows)for(auto& x:row)x=-1;}
 else audit_enabled=false;
 auto result=at::empty({256,6},at::TensorOptions().device(at::kCPU).dtype(at::kLong));
 std::copy(&task_rows[0][0],&task_rows[256][0],result.data_ptr<int64_t>());
 return result;
}
"""
    assert text.count(marker)==1
    text=text.replace(marker,marker+"\n"+extra)
    marker=""" }else if(mode==2){
  #pragma omp parallel for schedule(static)
  for(int job=0;job<B*H;++job){FTZ ftz;int n=job/H,h=job%H;"""
    extra=r"""
   if(audit_enabled){
    cpu_set_t mask;CPU_ZERO(&mask);sched_getaffinity(0,sizeof(mask),&mask);
    task_rows[job][0]=job;task_rows[job][1]=omp_get_thread_num();
    task_rows[job][2]=omp_get_num_threads();task_rows[job][3]=syscall(SYS_gettid);
    task_rows[job][4]=sched_getcpu();task_rows[job][5]=CPU_COUNT(&mask);
   }"""
    assert text.count(marker)==1
    text=text.replace(marker,marker+extra)
    marker="TORCH_LIBRARY(kda_decode_task_audit,m){"
    assert text.count(marker)==1
    text=text.replace(marker,marker+'\n m.def("task_audit(bool reset) -> Tensor");\n m.impl("task_audit",kda_decode_task_audit::task_audit);')
    path=AUDIT/"audit.cpp";path.write_text(text)
    os.environ.setdefault("MAX_JOBS","2")
    binary=load(name="decode_task_audit",sources=[str(path)],build_directory=str(AUDIT),
        extra_cflags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp","-ffp-contract=off"],
        extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
    receipt={"original_source_sha256":hashlib.sha256((PACKAGE/"native/decode.cpp").read_bytes()).hexdigest(),
        "audit_source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "binary_sha256":hashlib.sha256(Path(binary).read_bytes()).hexdigest(),
        "scope":"Same arithmetic with one untimed task audit; production binary unchanged"}
    (AUDIT/"manifest.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("DECODE_TASK_AUDIT_BUILT",flush=True)
def thread_snapshot(pid):
    rows=[]
    for path in (Path("/proc")/str(pid)/"task").iterdir():
        try:
            line=(path/"stat").read_text();r=line[line.rfind(")")+2:].split()
            tid=int(path.name)
            rows.append({"tid":tid,"start_ticks":int(r[19]),"state":r[0],"cpu":int(r[36]),
                "cpu_ticks":int(r[11])+int(r[12]),"affinity":sorted(os.sched_getaffinity(tid)),
                "name":(path/"comm").read_text().strip()})
        except (FileNotFoundError,ProcessLookupError):continue
    return rows
def sample(pid,out):
    assert Path("/.dockerenv").exists()
    os.sched_setaffinity(0,{int(os.environ.get("AMX_BENCH_SAMPLER_CPU",118))})
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    with Path(out).open("w") as f:
        while not stopped:
            try:rows=thread_snapshot(pid)
            except FileNotFoundError:break
            f.write(json.dumps({"unix":time.time(),"pid":pid,"threads":rows},separators=(",",":"))+"\n")
            f.flush();time.sleep(.5)
def install():
    import torch
    from runtime import decode,serving
    torch.ops.load_library(str(AUDIT/"decode_task_audit.so"))
    original=decode.OP;auditor=torch.ops.kda_decode_task_audit
    audited=False
    class Probe:
        def pack(self,*args):return original.pack(*args)
        def forward(self,*args):
            nonlocal audited
            row=serving._LAYER.get();c=serving.control()
            audit=not audited and row is not None and c["phase"]=="warmup" and args[-5]==2
            if audit:
                assert args[0].shape[0]==8
                before=thread_snapshot(os.getpid())
                auditor.task_audit(True)
            start=time.perf_counter_ns()
            result=(auditor if audit else original).forward(*args)
            elapsed=(time.perf_counter_ns()-start)/1e6
            if row is not None:
                row["native_dispatch_ms"]=elapsed
                if audit:
                    row["task_audit"]={"before_threads":before,"tasks":auditor.task_audit(False).tolist(),
                        "after_threads":thread_snapshot(os.getpid()),"timed_for_publication":False}
                    audited=True
            return result
    decode.OP=Probe()
def bmm_rebuild(cores,capture,out):
    assert Path("/.dockerenv").exists()
    domains=[list(range(8,40)),list(range(48,80)),list(range(88,120))]
    cpus=[domains[i%3][i//3] for i in range(cores)]
    assert set(cpus)<=os.sched_getaffinity(0)
    os.sched_setaffinity(0,cpus)
    os.environ.update(OMP_NUM_THREADS=str(cores),OMP_THREAD_LIMIT=str(cores),
        OMP_PROC_BIND="true",OMP_PLACES=",".join("{"+str(c)+"}" for c in cpus),
        OMP_WAIT_POLICY="PASSIVE",MKL_NUM_THREADS=str(cores),OPENBLAS_NUM_THREADS="1")
    import torch
    sys.path.insert(0,str(PACKAGE))
    from runtime import decode
    torch.set_num_threads(cores);torch.set_num_interop_threads(1)
    if os.environ.get("KMP_AFFINITY")=="disabled":
        import ctypes
        lib=ctypes.CDLL(str(PACKAGE/"build/native/affinity/affinity.so"))
        ids=(ctypes.c_int*cores)(*cpus)
        assert lib.bind_ordered(ids,cores)==0
    torch.ops.load_library(str(AUDIT/"decode_task_audit.so"))
    auditor=torch.ops.kda_decode_task_audit
    decode.OP=auditor
    capture=Path(capture)
    args=torch.load(capture,weights_only=False)["args"]
    storage=torch.ones(8,3*32*128+32+2*128,dtype=torch.bfloat16)
    x=storage[:,3*32*128+32:].view(8,2,128).transpose(0,1)
    w=torch.ones(2,4096,128,dtype=torch.bfloat16).transpose(1,2)
    result=torch.empty(2,8,4096,dtype=torch.bfloat16)
    def audit():
        auditor.task_audit(True)
        decode.forward(args,"FuseRow1",False)
        tasks=auditor.task_audit(False).tolist()
        assert [r[0] for r in tasks]==list(range(256))
        assert set(r[2] for r in tasks)=={cores}
        assert all(r[4]==cpus[r[1]] and r[5]==1 for r in tasks)
        return tasks
    audit()
    before=audit()
    before_threads=thread_snapshot(os.getpid())
    torch.bmm(x,w,out=result)
    bmm_threads=thread_snapshot(os.getpid())
    after=audit()
    old={r[3] for r in before};live={r["tid"] for r in bmm_threads};new={r[3] for r in after}
    record={"complete":True,"cores":cores,"model_loads":0,"performance_samples":0,
        "scope":"Same fused_fg_b_proj B8 BMM shape/strides, functional worker lifetime audit",
        "capture_path":str(capture),"capture_sha256":hashlib.sha256(capture.read_bytes()).hexdigest(),
        "bmm_shapes":[list(x.shape),list(w.shape)],"bmm_strides":[list(x.stride()),list(w.stride())],
        "workers_before":len(old),"previous_workers_surviving_bmm":len(old&live),
        "new_workers_in_next_kda":len(new-old),"before_threads":before_threads,
        "after_bmm_threads":bmm_threads,"tasks_before":before,"tasks_after":after}
    Path(out).write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({k:v for k,v in record.items() if k not in ("before_threads","after_bmm_threads","tasks_before","tasks_after")}),flush=True)

def summarize(runs,out):
    """Recompute the two diagnostic runs without importing Torch or loading models."""
    assert Path("/.dockerenv").exists()
    os.sched_setaffinity(0,{118})
    def read(p):return json.loads(p.read_text())
    def lines(p):
        with p.open() as f:
            for line in f:yield json.loads(line)
    summary={"scope":"Diagnosis only; original paper samples preserved",
        "model_loads":2,"pairs_per_load":1,"publication_accepted":False,"runs":{}}
    for policy in ("active","passive"):
        d=runs/("80_"+policy);load=d/"load0";status=read(load/"status.json")
        rows=list(lines(load/"layer_trace.jsonl"))
        main=[r for r in rows if r["control"]["phase"]=="main" and r["mode"]=="DECODE"]
        assert len(main)==189 and all(r["batch_size"]==8 and r["tokens"]==8 for r in main)
        audit_rows=[r for r in rows if "task_audit" in r]
        assert len(audit_rows)==1
        audit=audit_rows[0]["task_audit"];tasks=audit["tasks"]
        assert [r[0] for r in tasks]==list(range(256))
        assert {r[2] for r in tasks}=={80} and {r[1] for r in tasks}==set(range(80))
        assert all(r[5]==1 for r in tasks)
        cpus={r[4] for r in tasks};assert len(cpus)==80
        mapping={r[1]:r[4] for r in tasks}
        assert all(r[4]==mapping[r[1]] for r in tasks)
        before={r["tid"] for r in audit["before_threads"]}
        worker_tids={r[3] for r in tasks}
        metrics={}
        for variant in ("Base","FuseRow1"):
            selected=[r for r in main if r["control"]["variant"]==variant]
            mean=lambda key:sum(r[key] for r in selected)/len(selected)
            operator=mean("operator_ms");native=mean("native_dispatch_ms")
            metrics[variant]={"steps":len(selected),"operator_ms":operator,
                "native_dispatch_ms":native,"outside_native_ms":operator-native}
        counts=collections.Counter(r[1] for r in tasks)
        ticks=collections.Counter();previous={};identities=set();frames=0
        for frame in lines(load/"thread_samples.jsonl"):
            frames+=1
            for thread in frame["threads"]:
                identity=(thread["tid"],thread["start_ticks"]);identities.add(identity)
                mask=thread["affinity"]
                group="compute_pinned" if len(mask)==1 and mask[0] in cpus else (
                    "wide_compute" if len(mask)>1 and set(mask)<=cpus else "support_or_other")
                if identity in previous:
                    ticks[group]+=max(0,thread["cpu_ticks"]-previous[identity])
                previous[identity]=thread["cpu_ticks"]
        audits=list(lines(d/"isolation/audits.jsonl"));restored=read(d/"isolation/restored.json")
        assert status["complete"] and status["sampling_complete"] and status["server_exited"]
        assert status["isolation_failure"] is None and restored["complete"]
        assert not restored["errors"] and not restored["affinity_mismatches"]
        paired=[r for r in read(load/"paired.json")["rows"] if r["metric"]=="decode_operator_ms"][0]
        receipt=status["native_receipt"]["libraries"]["kda_decode_custom_20261202"]
        summary["runs"][policy]={"main":metrics,"paired_operator":paired,
            "task_audit":{"jobs":256,"workers":80,"distinct_cpus":80,"affinity_count":1,
                "heads_per_worker_histogram":dict(collections.Counter(counts.values())),
                "new_worker_tids_in_audited_kda":len(worker_tids-before),
                "threads_before":len(audit["before_threads"]),"threads_after":len(audit["after_threads"]),
                "warmup_only":True},
            "sampler":{"frames":frames,"thread_identities":len(identities),
                "cpu_ticks_delta":dict(ticks),"clock_ticks_per_second":os.sysconf("SC_CLK_TCK"),
                "scope":"Whole recorded request interval; pinned ticks include OpenMP spin, not useful-work utilization"},
            "isolation":{"audits":len(audits),"outside_userspace_overlap_max":max(
                len(a["outside_userspace_overlap"]) for a in audits),
                "plan":read(d/"isolation/plan.json"),"restored":restored,
                "server_exited":status["server_exited"],"ipc_cleanup_after":status["ipc_cleanup_after"]},
            "provenance":{"native":receipt,"environment":status["environment"],
                "input_sha256":status["input_sha256"],"output_sha256":status["output_sha256"],
                "model_revision":status["model_revision"],"image_digest":status["image_digest"]}}
    Path(out).write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({policy:{"main":v["main"],"tasks":v["task_audit"],"sampler":v["sampler"],
        "outside_overlap":v["isolation"]["outside_userspace_overlap_max"]} for policy,v in summary["runs"].items()},indent=2))

if __name__=="__main__":
    assert Path("/.dockerenv").exists()
    p=argparse.ArgumentParser()
    p.add_argument("--build",action="store_true")
    p.add_argument("--bmm-rebuild",action="store_true");p.add_argument("--cores",type=int)
    p.add_argument("--capture");p.add_argument("--summarize",type=Path)
    p.add_argument("--pid",type=int);p.add_argument("--out")
    args=p.parse_args()
    if args.build:build()
    elif args.bmm_rebuild:
        if not args.capture or not args.cores or not args.out:p.error("--bmm-rebuild requires --cores, --capture, --out")
        bmm_rebuild(args.cores,args.capture,args.out)
    elif args.summarize:summarize(args.summarize,args.out)
    else:sample(args.pid,args.out)
