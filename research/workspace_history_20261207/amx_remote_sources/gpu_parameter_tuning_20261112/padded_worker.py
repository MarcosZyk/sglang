"""Matched default GPU port, parameter-tuned port, and AMX-redesigned KDA."""
from padded_common import *
a=argparse.ArgumentParser();a.add_argument("--stage",required=True);a.add_argument("--cores",type=int,required=True);a.add_argument("--rep",type=int,required=True);args=a.parse_args()
P=O/args.stage;plan=json.loads((P/"plan.json").read_text())
for name,h in plan["hashes"].items():assert sha(R/name)==h,name
torch,trace,env,cpus=setup(args.cores)
out=P/f"worker_c{args.cores}_r{args.rep}.json";assert not out.exists()
active={"pid":os.getpid(),"start_tick":Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],
        "worker_rel":str(Path(__file__).relative_to(R)),"plan_sha256":sha(P/"plan.json"),"complete":False}
write(P/"active_worker.json",active)
rng=random.Random(plan["seed"]+args.cores*101+args.rep*7919)
rows=[];record={"complete":False,"stage":args.stage,"rep":args.rep,"environment":env,
                "plan_sha256":sha(P/"plan.json"),"rows":rows};write(out,record)
parameters=list(plan["parameters"]);rng.shuffle(parameters)
for pi,p in enumerate(parameters):
    cases=list(plan["selected_by_core"][str(args.cores)])
    if args.rep%2:cases.reverse()
    for case in cases:
        w=workload(torch,trace,case["lengths"])
        calls={"default_A":call(torch,w,"gpu_default"),"default_B":call(torch,w,"gpu_default"),
               "tuned_A":call(torch,w,"gpu_tuned",p),"tuned_B":call(torch,w,"gpu_tuned",p)}
        groups={"default":["default_A","default_B"],"tuned":["tuned_A","tuned_B"]}
        if args.stage=="confirm":
            calls.update({"amx_A":call(torch,w,"amx"),"amx_B":call(torch,w,"amx")})
            groups["amx"]=["amx_A","amx_B"]
        valid=check_calls(torch,w,calls)
        row={"parameters":p,"parameter_id":key(p),"case":case,"validation":valid,
             **measure(calls,w,plan,rng,groups)}
        row["default_to_tuned"]=pair_median(row,"default")/pair_median(row,"tuned")
        if args.stage=="confirm":
            row["tuned_to_amx"]=pair_median(row,"tuned")/pair_median(row,"amx")
            row["default_to_amx"]=pair_median(row,"default")/pair_median(row,"amx")
        rows.append(row);write(out,record)
        print(args.stage.upper(),args.cores,args.rep,pi+1,len(parameters),key(p),case["name"],
              {x:round(y["median_ms"],4) for x,y in row["variants"].items()},
              "AA",row["AA"],flush=True)
        if args.stage=="confirm" and args.cores==64 and args.rep==0:
            row["profiles"]=profiles(torch,w,p);write(out,record)
        del w
from balanced_affinity import verify
record.update(complete=True,last_affinity=verify(args.cores,cpus),all_AA_pass=all(x["all_AA_pass"] for x in rows),utc=utc())
write(out,record);active["complete"]=True;write(P/"active_worker.json",active)
print("WORKER COMPLETE",args.stage,args.cores,args.rep,len(rows),"ALL AA",record["all_AA_pass"],flush=True)
