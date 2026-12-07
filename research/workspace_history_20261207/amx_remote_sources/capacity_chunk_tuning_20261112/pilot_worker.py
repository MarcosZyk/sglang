"""Diagnostic capacity pilot: raw whole-operator clocks and phase wall/CPU costs."""
from capacity_common import *
import threading
a=argparse.ArgumentParser();a.add_argument("--stage",required=True);a.add_argument("--cores",type=int,required=True);a.add_argument("--rep",type=int,required=True);args=a.parse_args()
P=O/args.stage;plan=json.loads((P/"plan.json").read_text())
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
torch,trace,env,cpus=setup(args.cores)
from balanced_affinity import verify
out=P/f"worker_c{args.cores}_r{args.rep}.json";assert not out.exists()
active={"pid":os.getpid(),"start_tick":Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],
        "worker_rel":str(Path(__file__).relative_to(R)),"plan_sha256":sha(P/"plan.json"),"complete":False}
write(P/"active_worker.json",active)
rows=[];record={"complete":False,"diagnostic_only":True,"environment":env,"plan_sha256":sha(P/"plan.json"),"rows":rows,"started_utc":utc()}
write(out,record)
rng=random.Random(plan["seed"]+args.cores*101);policy=plan["pilot_policy"]
current={"case":"","variant":"","state":"initializing"};done=threading.Event()
def heartbeat():
    while not done.wait(30):
        print("PILOT HEARTBEAT",args.cores,dict(current),utc(),flush=True)
threading.Thread(target=heartbeat,daemon=True).start()
def once(op,w):
    reset(w);before=resource.getrusage(resource.RUSAGE_SELF);c0=time.thread_time_ns();t0=time.perf_counter_ns()
    op(0)
    t1=time.perf_counter_ns();c1=time.thread_time_ns();after=resource.getrusage(resource.RUSAGE_SELF)
    return {"ms":(t1-t0)/1e6,"caller_cpu_ms":(c1-c0)/1e6,
            "process_cpu_ms":1000*((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime)),
            "minor_faults":after.ru_minflt-before.ru_minflt,"voluntary_switches":after.ru_nvcsw-before.ru_nvcsw,
            "involuntary_switches":after.ru_nivcsw-before.ru_nivcsw}
def measure_pilot(calls,w):
    samples={k:[] for k in calls};orders=[]
    for op in calls.values():
        for _ in range(2):reset(w);op(0)
    def rounds(n):
        for _ in range(n):
            order=list(calls);rng.shuffle(order);orders.append(order)
            for label in order:
                for _ in range(policy["warmups"]):reset(w);calls[label](0)
                samples[label].append(once(calls[label],w))
    rounds(policy["initial_timed_trials"])
    first=statistics.median(x["ms"] for x in samples["candidate"])
    if first<policy["repeat_short_below_ms"]:rounds(policy["short_trials"]-policy["initial_timed_trials"])
    result={k:{"median_ms":statistics.median(x["ms"] for x in v),"samples":v} for k,v in samples.items()}
    return {"variants":result,"orders":orders,"timed_trials":len(samples["candidate"]),"adaptive_basis_ms":first}
def profile(w,p,candidate_ms):
    current["state"]="observer validation/profiling"
    primary=call(torch,w,p);obs=call(torch,w,p,profile=True)
    reset(w);plain=primary(0)[0].clone();state=w["state"].clone()
    reset(w);out,ret,stats=obs(0)
    assert torch.equal(plain,out) and torch.equal(state,w["state"]) and stats.numel()==16
    n=policy["expensive_profile_trials"] if candidate_ms>policy["profile_expensive_above_ms"] else policy["profile_trials"]
    rows=[]
    for _ in range(n):
        reset(w);t0=time.perf_counter_ns();observed=obs(0);t1=time.perf_counter_ns()
        stats=observed[2].tolist();wall=[x*1000 for x in stats[:8]];cpu=[x*1000 for x in stats[8:]]
        rows.append({"wall_ms":(t1-t0)/1e6,"phase_ms":wall,"phase_process_cpu_ms":cpu,
                     "phase_effective_cores":[c/t if t>0 else 0 for c,t in zip(cpu,wall)]})
    return {"bitwise_verified":True,"phase_names":PHASES,"samples":rows,
            "scope":"Observer phase costs; not numeric-core benchmark; elapsed/process CPU estimates do not measure cache misses."}
for case in [c for c in plan["cases"] if c["cores"]==args.cores]:
    current.update(case=case["name"],variant="inputs",state="preparing")
    w=workload(torch,trace,case["lengths"],heads=case["heads"])
    for v in case["variants"]:
        p=v["parameters"];current.update(variant=v["id"],state="validation")
        print("PILOT START",case["name"],v["id"],v["labels"],"jobs",v["counts"]["jobs"],flush=True)
        calls={"anchor":previous.call(torch,w,"gpu_tuned",ANCHOR),"candidate":call(torch,w,p),"amx":previous.call(torch,w,"amx")}
        validation=check_calls(torch,w,calls)
        current["state"]="numeric clocks"
        clocks=measure_pilot(calls,w)
        row={"case":{k:case[k] for k in ["name","cores","heads","lengths"]},"candidate":v,"validation":validation,**clocks}
        row["anchor_to_candidate"]=clocks["variants"]["anchor"]["median_ms"]/clocks["variants"]["candidate"]["median_ms"]
        row["candidate_to_amx"]=clocks["variants"]["candidate"]["median_ms"]/clocks["variants"]["amx"]["median_ms"]
        row["profiles"]=profile(w,p,clocks["variants"]["candidate"]["median_ms"])
        rows.append(row);write(out,record)
        print("PILOT RESULT",case["name"],v["id"],{k:round(x["median_ms"],5) for k,x in clocks["variants"].items()},
              "anchor_to_candidate",round(row["anchor_to_candidate"],5),
              "phases_ms",[round(statistics.median(s["phase_ms"][i] for s in row["profiles"]["samples"]),4) for i in range(8)],flush=True)
    del w
done.set();record.update(complete=True,utc=utc(),last_affinity=verify(args.cores,cpus),row_count=len(rows))
write(out,record);active["complete"]=True;write(P/"active_worker.json",active)
print("PILOT WORKER COMPLETE",args.cores,len(rows),flush=True)
