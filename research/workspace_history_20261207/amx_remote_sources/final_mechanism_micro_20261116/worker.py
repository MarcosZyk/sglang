"""Final-design component controls in one fresh, balanced 64-core process."""
from micro_common import *
import argparse
p=argparse.ArgumentParser();p.add_argument("--stage",required=True);p.add_argument("--rep",type=int,required=True);a=p.parse_args()
D=O/a.stage;plan=json.loads((D/"plan.json").read_text())
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
out=D/f"worker_c64_r{a.rep}.json";assert not out.exists()
active={"pid":os.getpid(),"start_tick":Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],
        "worker_rel":str(Path(__file__).relative_to(R)),"plan_sha256":sha(D/"plan.json"),"complete":False}
write(D/"active_worker.json",active)
torch,trace,env,cpus=setup(64);rng=random.Random(plan["seed"]+a.rep)
record={"complete":False,"rep":a.rep,"environment":env,"plan_sha256":sha(D/"plan.json"),"rows":[],"validation":[]}
guard=old.base.workload(torch,trace,[1,17,65],heads=8,nonzero=True,strided=True,invalid=True)
for arm in plan["arms"]:record["validation"].append({"case":"API_guards","arm":arm["name"],**check(torch,guard,arm["variant"])})
del guard;write(out,record)
for case in plan["cases"]:
    w=old.base.workload(torch,trace,case["lengths"])
    for arm in plan["arms"]:record["validation"].append({"case":case["name"],"arm":arm["name"],**check(torch,w,arm["variant"])})
    row={"case":case,"heads":w["H"],"chunk":32,**measure(torch,w,plan,rng)}
    record["rows"].append(row);write(out,record)
    print("MICRO",a.rep,case["name"],{n:round(v["median_ms"],5) for n,v in row["variants"].items()},
          "AA",row["all_AA_pass"],"PROFILE",{k:round(v["profile_to_numeric_ratio"],4) for k,v in row["observer_overhead"].items()},flush=True)
    del w
from balanced_affinity import verify
record.update(complete=True,last_affinity=verify(64,cpus),finished_utc=utc(),
              all_AA_pass=all(x["all_AA_pass"] for x in record["rows"]),
              all_observers_within_limit=all(v["within_diagnostic_limit"] for x in record["rows"] for v in x["observer_overhead"].values()))
write(out,record);active["complete"]=True;write(D/"active_worker.json",active)
print("MICRO WORKER COMPLETE",a.rep,record["all_AA_pass"],record["all_observers_within_limit"],flush=True)
