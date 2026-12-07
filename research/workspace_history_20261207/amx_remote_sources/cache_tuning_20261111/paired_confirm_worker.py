"""Adjacent randomized A/A replicas and fresh-state single-request comparisons."""
from common_v3 import *
import argparse
p=argparse.ArgumentParser();p.add_argument("--cores",type=int,required=True);p.add_argument("--rep",type=int,required=True);a=p.parse_args()
P=O/"paired_confirm";plan=json.loads((P/"plan.json").read_text())
for name,h in plan["hashes"].items():assert sha(R/name)==h,name
torch,trace,receipt,cpus=setup_v3(a.cores)
out=P/f"worker_c{a.cores}_r{a.rep}.json";assert not out.exists()
active=dict(pid=os.getpid(),start_tick=Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],worker_rel=str(Path(__file__).relative_to(R)),plan_sha256=sha(P/"plan.json"),complete=False)
write(P/"active_worker.json",active);rng=random.Random(plan["seed"]+100*a.cores+a.rep)
rows=[];record=dict(complete=False,stage="paired_confirm",rep=a.rep,environment=receipt,plan_sha256=sha(P/"plan.json"),rows=rows,scope=plan["scope"]);write(out,record)
def measure_local(calls,groups,w):
 collected={x:[] for x in calls};orders=[];pair_ratio_samples=[]
 for name,op in calls.items():
  reset(w)
  for j in range(3):op(j)
 for window in range(plan["windows"]):
  win={x:[] for x in calls};window_order=[]
  position_order={}
  for group,items in groups.items():
   if len(items)==2:
    position_order[group]=[0]*(plan["trials_per_window"]//2)+[1]*(plan["trials_per_window"]//2);rng.shuffle(position_order[group])
  for trial in range(plan["trials_per_window"]):
   order=list(groups);rng.shuffle(order);trial_order=[]
   for group in order:
    labels=list(groups[group])
    if len(labels)==2 and position_order[group][trial]:labels.reverse()
    trial_order.append(labels)
    # Replicas are measured next to each other; their order is randomized BEFORE clocks.
    local_pair=[]
    for name in labels:
     reset(w)
     for j in range(plan["warmup_calls_per_timed_call"]):calls[name](j)
     reset(w)
     before=resource.getrusage(resource.RUSAGE_SELF);s0=schedstat();c0=time.thread_time_ns();t0=time.perf_counter_ns()
     calls[name](0)
     t1=time.perf_counter_ns();c1=time.thread_time_ns();s1=schedstat();after=resource.getrusage(resource.RUSAGE_SELF)
     sample=dict(ms=(t1-t0)/1e6,caller_cpu_ms=(c1-c0)/1e6,process_cpu_ms=1000*((after.ru_utime+after.ru_stime)-(before.ru_utime+before.ru_stime)),
      minor_faults=after.ru_minflt-before.ru_minflt,caller_runqueue_ms=(s1[1]-s0[1])/1e6,voluntary_context_switches=after.ru_nvcsw-before.ru_nvcsw,involuntary_context_switches=after.ru_nivcsw-before.ru_nivcsw)
     win[name].append(sample);local_pair.append(sample["ms"])
    if len(labels)==2:pair_ratio_samples.append(dict(group=group,window=window,trial=trial,order=labels,raw_ratio=max(local_pair)/min(local_pair)))
   window_order.append(trial_order)
  orders.append(window_order)
  for name,data in win.items():collected[name].append(dict(median_ms=statistics.median(x["ms"] for x in data),all_ms=[x["ms"] for x in data],samples=data))
 return dict(orders=orders,adjacent_AA_raw_pairs=pair_ratio_samples,variants={name:dict(median_ms=statistics.median(x["median_ms"] for x in data),windows=data) for name,data in collected.items()})
for case in plan["selected_by_core"][str(a.cores)]:
 w=workload(torch,trace,case["lengths"])
 calls={"current_A":call(torch,w,a.cores),"current_B":call(torch,w,a.cores)};groups={"current_replica":["current_A","current_B"]}
 arms=plan["arms"] if a.cores==64 else plan["sensitivity_arms"]
 for arm in arms:calls[arm["name"]]=call_arm(torch,w,a.cores,arm)
 for name in calls:
  if name in ["current_A","current_B","GPU_port_A","GPU_port_B"]:continue
  groups[name]=[name]
 if "GPU_port_A" in calls:groups["GPU_reference_replica"]=["GPU_port_A","GPU_port_B"]
 validation=correctness(torch,w,calls);row=dict(case=case,heads=w["H"],validation=validation,**measure_local(calls,groups,w))
 row["AA_control"]=aa_gate(row)
 if "GPU_port_A" in calls:
  ga=row["variants"]["GPU_port_A"]["median_ms"];gb=row["variants"]["GPU_port_B"]["median_ms"];dev=max(ga/gb,gb/ga)-1.
  row["GPU_AA_control"]=dict(pass_gate=dev<=.05,max_relative_deviation=dev,limit=.05)
 rows.append(row);write(out,record)
 print("PAIRED",a.cores,a.rep,case["name"],{n:round(x["median_ms"],6) for n,x in row["variants"].items()},"AA",row["AA_control"],"GPU_AA",row.get("GPU_AA_control"),flush=True)
 if a.rep==0 and a.cores==64:
  row["profiles"]=[profiles_arm(torch,w,a.cores,x,5) for x in plan["profile_arms"]];write(out,record)
 del w
from balanced_affinity import verify
record.update(complete=True,last_affinity=verify(a.cores,cpus),all_AA_pass=all(x["AA_control"]["pass_gate"] and x.get("GPU_AA_control",{"pass_gate":True})["pass_gate"] for x in rows),finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
write(out,record);active["complete"]=True;write(P/"active_worker.json",active)
print("PAIRED COMPLETE",a.cores,a.rep,record["all_AA_pass"],flush=True)
