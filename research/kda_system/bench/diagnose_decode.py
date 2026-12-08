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
    os.sched_setaffinity(0,{118})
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
if __name__=="__main__":
    assert Path("/.dockerenv").exists()
    p=argparse.ArgumentParser()
    p.add_argument("--build",action="store_true")
    p.add_argument("--pid",type=int);p.add_argument("--out")
    args=p.parse_args()
    if args.build:build()
    else:sample(args.pid,args.out)
