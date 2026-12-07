"""Frozen randomized A/A and A/B cache screening/confirmation, full KDA boundary."""
from pathlib import Path
import argparse,json,random
from common_v3 import *
p=argparse.ArgumentParser();p.add_argument("--stage",choices=["final_confirm","padding_confirm"],required=True);p.add_argument("--cores",type=int,required=True);p.add_argument("--rep",type=int,required=True);a=p.parse_args()
P=O/a.stage;plan=json.loads((P/"plan.json").read_text())
for name,h in plan["hashes"].items():assert sha(R/name)==h,name
torch,trace,receipt,cpus=setup_v3(a.cores)
out=P/f"worker_c{a.cores}_r{a.rep}.json";assert not out.exists()
tick=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19]
active=dict(pid=os.getpid(),start_tick=tick,worker_rel=str(Path(__file__).relative_to(R)),plan_sha256=sha(P/"plan.json"),complete=False)
write(P/"active_worker.json",active)
rng=random.Random(plan["seed"]+100*a.cores+a.rep);rows=[]
record=dict(complete=False,stage=a.stage,rep=a.rep,environment=receipt,plan_sha256=sha(P/"plan.json"),rows=rows,scope=plan["scope"])
write(out,record)
for case in plan["selected_by_core"][str(a.cores)]:
 w=workload(torch,trace,case["lengths"])
 calls={"current_A":call(torch,w,a.cores),"current_B":call(torch,w,a.cores)}
 if a.stage=="padding_confirm":
  base=dict(module="kda_cache_v3",variant=2,chunk=128)
  calls={"current_A":call_arm(torch,w,a.cores,base),"current_B":call_arm(torch,w,a.cores,base)}
 arms=plan["arms"] if a.cores==64 else plan["sensitivity_arms"]
 for arm in arms:calls[arm["name"]]=call_arm(torch,w,a.cores,arm)
 validation=correctness(torch,w,calls)
 row=dict(case=case,heads=w["H"],validation=validation,**measure(calls,w,rng,plan["windows"],plan["calls_per_window"],plan["warmup_calls"]))
 row["AA_control"]=aa_gate(row)
 if "GPU_port_A" in row["variants"]:
  ga=row["variants"]["GPU_port_A"]["median_ms"];gb=row["variants"]["GPU_port_B"]["median_ms"];dev=max(ga/gb,gb/ga)-1.
  row["GPU_AA_control"]=dict(pass_gate=dev<=.05,max_relative_deviation=dev,limit=.05)
 rows.append(row);write(out,record)
 print("TIMING",a.stage,a.cores,a.rep,case["name"],{k:round(x["median_ms"],6) for k,x in row["variants"].items()},"AA",row["AA_control"],flush=True)
 # Profiling after uninstrumented timing; never its denominator.
 if (a.rep==0 or a.stage=="padding_confirm") and a.cores==64:
  row["profiles"]=[profiles_arm(torch,w,a.cores,x,plan["profile_calls"]) for x in plan["profile_arms"]]
  write(out,record)
 del w
from balanced_affinity import verify
record.update(complete=True,last_affinity=verify(a.cores,cpus),all_AA_pass=all(x["AA_control"]["pass_gate"] and x.get("GPU_AA_control",{"pass_gate":True})["pass_gate"] for x in rows),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
write(out,record);active["complete"]=True;write(P/"active_worker.json",active)
print("COMPLETE",a.stage,a.cores,a.rep,len(rows),"all_AA_pass",record["all_AA_pass"],flush=True)
