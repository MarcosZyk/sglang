"""Matched A/A confirmation: C64 reference, capacity-derived parameters, AMX design."""
from capacity_common import *
import threading
a=argparse.ArgumentParser();a.add_argument("--stage",required=True);a.add_argument("--cores",type=int,required=True);a.add_argument("--rep",type=int,required=True);args=a.parse_args()
P=O/args.stage;plan=json.loads((P/"plan.json").read_text())
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
torch,trace,env,cpus=setup(args.cores,observer=False)
from balanced_affinity import verify
out=P/f"worker_c{args.cores}_r{args.rep}.json";assert not out.exists()
active={"pid":os.getpid(),"start_tick":Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],
        "worker_rel":str(Path(__file__).relative_to(R)),"plan_sha256":sha(P/"plan.json"),"complete":False}
write(P/"active_worker.json",active)
rng=random.Random(plan["seed"]+args.cores*101+args.rep*7919)
rows=[];record={"complete":False,"stage":args.stage,"rep":args.rep,"environment":env,"plan_sha256":sha(P/"plan.json"),"rows":rows}
write(out,record)
current={"case":"","variant":"","state":"initializing"};done=threading.Event()
def heartbeat():
    while not done.wait(30):print("CONFIRM HEARTBEAT",args.cores,args.rep,dict(current),utc(),flush=True)
threading.Thread(target=heartbeat,daemon=True).start()
cases=[c for c in plan["cases"] if c["cores"]==args.cores]
if args.rep%2:cases.reverse()
for case in cases:
    current.update(case=case["name"],state="preparing")
    w=workload(torch,trace,case["lengths"],heads=case["heads"])
    variants=list(case["variants"]);rng.shuffle(variants)
    for v in variants:
        p=v["parameters"];current.update(variant=v["id"],state="validating")
        calls={"anchor_A":previous.call(torch,w,"gpu_tuned",ANCHOR),"anchor_B":previous.call(torch,w,"gpu_tuned",ANCHOR),
               "capacity_A":call(torch,w,p),"capacity_B":call(torch,w,p),
               "amx_A":previous.call(torch,w,"amx"),"amx_B":previous.call(torch,w,"amx")}
        groups={x:[x+"_A",x+"_B"] for x in ["anchor","capacity","amx"]}
        valid=check_calls(torch,w,calls)
        print("CONFIRM START",case["name"],args.rep,v["id"],v["labels"],flush=True)
        current["state"]="matched numerical clocks"
        clocks=measure(calls,w,plan,rng,groups)
        row={"case":{k:case[k] for k in ["name","cores","heads","lengths"]},"candidate":v,"validation":valid,**clocks}
        row["anchor_to_capacity"]=pair_median(row,"anchor")/pair_median(row,"capacity")
        row["capacity_to_amx"]=pair_median(row,"capacity")/pair_median(row,"amx")
        row["anchor_to_amx"]=pair_median(row,"anchor")/pair_median(row,"amx")
        rows.append(row);write(out,record)
        print("CONFIRM RESULT",case["name"],args.rep,v["id"],{x:round(pair_median(row,x),5) for x in ["anchor","capacity","amx"]},
              "anchor_to_capacity",round(row["anchor_to_capacity"],6),"capacity_to_amx",round(row["capacity_to_amx"],6),
              "AA",row["AA"],flush=True)
    del w
done.set();record.update(complete=True,utc=utc(),last_affinity=verify(args.cores,cpus),all_AA_pass=all(r["all_AA_pass"] for r in rows))
write(out,record);active["complete"]=True;write(P/"active_worker.json",active)
print("CONFIRM WORKER COMPLETE",args.cores,args.rep,len(rows),"AA",record["all_AA_pass"],flush=True)
