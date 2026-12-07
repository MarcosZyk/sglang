"""Freeze the ordinary inverse-scratch lifecycle diagnostic."""
from capacity_common import *
import subprocess
a=argparse.ArgumentParser();a.add_argument("action");a.add_argument("stage");args=a.parse_args();assert args.stage=="scratch"
if args.action!="prepare":
    subprocess.run([sys.executable,str(S/"campaign_management_v2.py"),args.action,args.stage],check=True);raise SystemExit(0)
P=O/args.stage;P.mkdir(parents=True,exist_ok=True);assert not (P/"plan.json").exists()
build=json.loads((O/"kda_gpu_capacity_scratch_BUILD.json").read_text());assert build["complete"]
files=[S/"scratch_management.py",S/"scratch_worker.py",S/"run_scratch.sh",S/"capacity_common.py",S/"campaign_management_v2.py",O/"kda_gpu_capacity_scratch_BUILD.json",O/"SCRATCH_DERIVATION.json",O/"SCRATCH_LIFETIME_ONLY_DIFF.patch",O/"DESIGN_PLAN.json",O/"PILOT_SUMMARY.json",TRACE]
files += [R/f for f in build["hashes"]]
plan={"frozen_before_timing":True,"diagnostic_only":True,"utc":utc(),"configs":[{"cores":64,"rep":rep} for rep in range(3)],"seed":2026111231,
      "parameters":[{"lengths":[1286],"chunk":64},{"lengths":[1286],"chunk":656},{"lengths":[6843],"chunk":64},{"lengths":[6843],"chunk":3424}],
      "trials":4,"long_trials":2,"warmups":1,"state":"Identical zero FP32 state, reset and warmup outside timing.",
      "scope":"Ordinary L/M inverse scratch allocation-lifetime intervention. Full inverse/packing/stages remain unchanged; not a redesign benchmark.",
      "hashes":{str(f.relative_to(R)):sha(f) for f in dict.fromkeys(files)}}
write(P/"plan.json",plan);print("FROZEN SCRATCH DIAGNOSTIC",flush=True)
