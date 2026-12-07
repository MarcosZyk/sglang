"""Phase timing with a common backing pointer and paired identical-path controls."""
from common_layout import *
import argparse
p=argparse.ArgumentParser();p.add_argument("--cores",type=int,required=True);p.add_argument("--rep",type=int,required=True);args=p.parse_args()
P=O/"layout_phase";plan=json.loads((P/"plan.json").read_text())
for name,h in plan["hashes"].items():assert sha(R/name)==h,name
torch,trace,receipt,cpus=setup_layout(args.cores);out=P/f"worker_c{args.cores}_r{args.rep}.json";assert not out.exists()
active=dict(pid=os.getpid(),start_tick=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],
 worker_rel=str(Path(__file__).relative_to(R)),plan_sha256=sha(P/"plan.json"),complete=False);write(P/"active_worker.json",active)
rng=random.Random(plan["seed"]+100*args.cores+args.rep);rows=[]
record=dict(complete=False,stage="layout_phase",rep=args.rep,environment=receipt,rows=rows,plan_sha256=sha(P/"plan.json"),scope=plan["scope"]);write(out,record)
for C in plan["chunks"]:
 w=layout_case(torch,trace,C);validation=validate_layout_case(torch,w)
 panels=list(plan["panels"]);rng.shuffle(panels)
 for panel in panels:
  collected={f"ld{ld}_{label}":[] for ld in plan["row_strides"] for label in ["A","B"]};orders=[]
  for window in range(plan["windows"]):
   samples={name:[] for name in collected};order_log=[]
   positions={ld:[0]*(plan["trials_per_window"]//2)+[1]*(plan["trials_per_window"]//2) for ld in plan["row_strides"]}
   for values in positions.values():rng.shuffle(values)
   for trial in range(plan["trials_per_window"]):
    order=list(plan["row_strides"]);rng.shuffle(order);order_trial=[]
    for ld in order:
     labels=["A","B"] if positions[ld][trial]==0 else ["B","A"];order_trial.append(dict(ld=ld,labels=labels))
     for label in labels:
      for j in range(plan["warmups_per_timed_call"]):w["run"](ld,panel,plan["iterations_per_phase_call"])
      c0=time.thread_time_ns();t0=time.perf_counter_ns()
      w["run"](ld,panel,plan["iterations_per_phase_call"])
      t1=time.perf_counter_ns();c1=time.thread_time_ns()
      samples[f"ld{ld}_{label}"].append(dict(ms=(t1-t0)/1e6,caller_cpu_ms=(c1-c0)/1e6))
    order_log.append(order_trial)
   orders.append(order_log)
   for name,data in samples.items():
    collected[name].append(dict(median_ms=statistics.median(x["ms"] for x in data),samples=data))
  variants={name:dict(median_ms=statistics.median(x["median_ms"] for x in wins),windows=wins) for name,wins in collected.items()}
  gates={}
  for ld in plan["row_strides"]:
   a=variants[f"ld{ld}_A"]["median_ms"];b=variants[f"ld{ld}_B"]["median_ms"];dev=max(a/b,b/a)-1
   gates[str(ld)]=dict(pass_gate=dev<=plan["AA_limit"],max_relative_deviation=dev,limit=plan["AA_limit"])
  row=dict(chunk=C,value_panel=panel,pointers=w["pointers"],validation=validation,variants=variants,orders=orders,AA_controls=gates)
  rows.append(row);write(out,record)
  print("LAYOUT PHASE",args.rep,"C",C,"R",panel,{k:round(v["median_ms"]/plan["iterations_per_phase_call"],6) for k,v in variants.items()},"AA",gates,flush=True)
 del w
from balanced_affinity import verify
record.update(complete=True,final_affinity=verify(args.cores,cpus),all_AA_pass=all(x["pass_gate"] for row in rows for x in row["AA_controls"].values()),
 finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write(out,record);active["complete"]=True;write(P/"active_worker.json",active)
print("LAYOUT PHASE COMPLETE",args.rep,record["all_AA_pass"],flush=True)
