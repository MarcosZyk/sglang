"""One fresh process, final C64 tuned reference and C32 redesign with matched observers."""
from common_breakdown import *
import argparse
p=argparse.ArgumentParser();p.add_argument("--stage",required=True);p.add_argument("--rep",type=int,required=True);a=p.parse_args()
D=O/a.stage;plan=json.loads((D/"plan.json").read_text())
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
out=D/f"worker_c64_r{a.rep}.json";assert not out.exists()
active={"pid":os.getpid(),"start_tick":Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],
        "worker_rel":str(Path(__file__).relative_to(R)),"plan_sha256":sha(D/"plan.json"),"complete":False}
write(D/"active_worker.json",active)
torch,trace,env,cpus=setup(64)
record={"complete":False,"rep":a.rep,"environment":env,"plan_sha256":sha(D/"plan.json"),
        "GPU_phase_names":GPU_PHASES,"AMX_phase_names":AMX_PHASES,"observer_validation":[],"rows":[]}
write(out,record);rng=random.Random(plan["seed"]+a.rep)
# Observer equality also covers nonzero state, tails, unused slots, negative index and noncontiguous Q/K/V.
guard=base.workload(torch,trace,[1,17,65],heads=8,nonzero=True,strided=True,invalid=True)
for design,chunk in [("gpu",64),("amx",32),("amx",64)]:
    record["observer_validation"].append({"case":"API_guards",**validate_observer(torch,guard,design,chunk)})
del guard
for case in plan["cases"]:
    w=base.workload(torch,trace,case["lengths"])
    bridge=case["name"] in plan["bridge_cases"]
    checks=[]
    for design,chunk in [("gpu",64),("amx",32)]+([("amx",64)] if bridge else []):
        checks.append(validate_observer(torch,w,design,chunk))
    record["observer_validation"].extend({"case":case["name"],**x} for x in checks)
    cross=base.check_calls(torch,w,{"tuned_gpu":call(torch,w,"gpu"),"amx":call(torch,w,"amx")})
    row={"case":case,"heads":w["H"],"D":128,"amx_policy":amx_policy(torch,w),"cross_design_validation":cross,
         **measure(torch,w,plan,rng,bridge)}
    record["rows"].append(row);write(out,record)
    print("BREAKDOWN",a.rep,case["name"],{n:round(v["median_ms"],5) for n,v in row["variants"].items()},
          "AA",row["all_AA_pass"],"OBSERVER",{k:round(v["profile_to_numeric_ratio"],4) for k,v in row["observer_overhead"].items()},flush=True)
    del w
from balanced_affinity import verify
record.update(complete=True,last_affinity=verify(64,cpus),finished_utc=utc(),
              all_AA_pass=all(x["all_AA_pass"] for x in record["rows"]),
              all_observers_within_limit=all(v["within_diagnostic_limit"] for x in record["rows"] for v in x["observer_overhead"].values()))
write(out,record);active["complete"]=True;write(D/"active_worker.json",active)
print("WORKER COMPLETE",a.rep,record["all_AA_pass"],record["all_observers_within_limit"],flush=True)
