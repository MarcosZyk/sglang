"""Freeze an unchanged-source full-cohort repeat; retain every rejected receipt."""
from capacity_common import *
import copy,subprocess,re
a=argparse.ArgumentParser();a.add_argument("action");a.add_argument("stage");args=a.parse_args()
assert re.fullmatch(r"confirm_repeat[0-9]{2}",args.stage)
if args.action!="prepare":
    subprocess.run([sys.executable,str(S/"campaign_management_v2.py"),args.action,args.stage],check=True)
    raise SystemExit(0)
P=O/args.stage;P.mkdir(parents=True,exist_ok=True);assert not (P/"plan.json").exists()
request_path=O/(args.stage+"_REQUEST.json");request=json.loads(request_path.read_text())
assert request["complete"] and request["stage"]==args.stage
aggregate_path=R/request["aggregate_path"];assert sha(aggregate_path)==request["aggregate_sha256"]
assert not json.loads(aggregate_path.read_text())["complete"]
original=json.loads((O/"confirm/plan.json").read_text())
for f,h in original["hashes"].items():assert sha(R/f)==h,f
plan=copy.deepcopy(original)
plan.update(stage=args.stage,utc=utc(),cases=request["cases"],windows=21,
            configs=[{"cores":c,"rep":rep} for rep in range(3) for c in dict.fromkeys(x["cores"] for x in request["cases"])],
            repeat_policy=request["reason"],protocol_refinement="21 windows predeclared after repeated A/A instability; same trials, warmups, clock, state, and numerical implementations.",original_campaign="confirm",request_sha256=sha(request_path))
extra=[S/"repeat_management_v2.py",S/"run_repeat_v2.sh",S/"aggregate_confirm.py",request_path,aggregate_path]
for stage in request["previous_stages"]:
    extra += [O/stage/"plan.json",O/stage/"ENVIRONMENT_RESTORED.json",*sorted((O/stage).glob("worker_*.json"))]
plan["hashes"].update({str(f.relative_to(R)):sha(f) for f in extra})
write(P/"plan.json",plan)
print("FROZEN COMPLETE COHORT REPEAT",args.stage,len(plan["configs"]),"fresh processes",len(plan["cases"]),"geometries",flush=True)
