"""Bitwise allocation-lifetime control and matched wall/page-fault diagnostics."""
from capacity_common import *
import threading
a=argparse.ArgumentParser();a.add_argument("--stage");a.add_argument("--cores",type=int);a.add_argument("--rep",type=int);args=a.parse_args()
P=O/args.stage;plan=json.loads((P/"plan.json").read_text())
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
torch,trace,env,cpus=setup(args.cores,observer=False)
from balanced_affinity import verify
build=json.loads((O/"kda_gpu_capacity_scratch_BUILD.json").read_text())
for f,h in build["hashes"].items():assert sha(R/f)==h,f
torch.ops.load_library(str(R/build["binary"]));env["scratch_binary"]={"path":build["binary"],"sha256":sha(R/build["binary"])}
out=P/f"worker_c{args.cores}_r{args.rep}.json";assert not out.exists()
active={"pid":os.getpid(),"start_tick":Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],"worker_rel":str(Path(__file__).relative_to(R)),"plan_sha256":sha(P/"plan.json"),"complete":False}
write(P/"active_worker.json",active)
def reused(w,p):
    argv=(*w["x"],w["state"],w["idx"],w["cu"])
    return lambda _:torch.ops.kda_gpu_capacity_scratch.core(*argv,p["chunk"],True,True,p["state_tile"],p["output_tile"],p["dot_n"],p["inverse_padding"])
checks=[];rows=[];record={"complete":False,"diagnostic_only":True,"rep":args.rep,"environment":env,"checks":checks,"rows":rows,"plan_sha256":sha(P/"plan.json")}
write(out,record)
torch.manual_seed(2026111231)
for C in [32,48,64,128,176,656,3424]:
    w=workload(torch,trace,[0,17,129],heads=2,nonzero=True,strided=True,invalid=True);p=dict(ANCHOR,chunk=C)
    reset(w);original=call(torch,w,p)(0)[0].clone();st=w["state"].clone()
    reset(w);candidate,ret=reused(w,p)(0)
    assert torch.equal(candidate,original) and torch.equal(st,w["state"]) and ret.data_ptr()==w["state"].data_ptr()
    checks.append({"kind":"scratch_source_copy_bitwise","C":C});print("SCRATCH CHECK",args.rep,C,flush=True)
    del w
rng=random.Random(plan["seed"]+args.rep*7919)
for case in plan["parameters"]:
    p=dict(ANCHOR,chunk=case["chunk"]);w=workload(torch,trace,case["lengths"])
    calls={"original":call(torch,w,p),"reused":reused(w,p),"anchor":previous.call(torch,w,"gpu_tuned",ANCHOR),"amx":previous.call(torch,w,"amx")}
    validation=check_calls(torch,w,calls)
    reset(w);o=call(torch,w,p)(0)[0].clone();st=w["state"].clone()
    reset(w);s=reused(w,p)(0)[0]
    assert torch.equal(o,s) and torch.equal(st,w["state"])
    samples={k:[] for k in calls};orders=[]
    print("SCRATCH START",args.rep,case,flush=True)
    for op in calls.values():
        for _ in range(2):reset(w);op(0)
    for trial in range(plan["long_trials"] if p["chunk"]>=1296 else plan["trials"]):
        order=list(calls);rng.shuffle(order);orders.append(order)
        for label in order:
            for _ in range(plan["warmups"]):reset(w);calls[label](0)
            reset(w);before=resource.getrusage(resource.RUSAGE_SELF);t0=time.perf_counter_ns();calls[label](0);t1=time.perf_counter_ns();after=resource.getrusage(resource.RUSAGE_SELF)
            samples[label].append({"ms":(t1-t0)/1e6,"process_cpu_ms":1000*((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime)),
                                   "minor_faults":after.ru_minflt-before.ru_minflt,"involuntary_switches":after.ru_nivcsw-before.ru_nivcsw})
    variants={label:{"median_ms":statistics.median(s["ms"] for s in ss),"median_minor_faults":statistics.median(s["minor_faults"] for s in ss),"samples":ss} for label,ss in samples.items()}
    row={"case":case,"parameters":p,"bitwise_verified":True,"validation":validation,"variants":variants,"orders":orders,
         "original_to_reused":variants["original"]["median_ms"]/variants["reused"]["median_ms"]}
    rows.append(row);write(out,record)
    print("SCRATCH RESULT",args.rep,case,{k:(round(v["median_ms"],4),v["median_minor_faults"]) for k,v in variants.items()},
          "speedup",row["original_to_reused"],flush=True)
    del w
record.update(complete=True,utc=utc(),last_affinity=verify(args.cores,cpus));write(out,record);active["complete"]=True;write(P/"active_worker.json",active)
print("SCRATCH WORKER COMPLETE",args.rep,flush=True)
