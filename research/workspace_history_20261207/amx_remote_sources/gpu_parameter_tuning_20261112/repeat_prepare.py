"""Freeze a new three-process repeat for every rejected geometry/core cohort."""
from padded_common import *
import copy,re
a=argparse.ArgumentParser();a.add_argument("stage");args=a.parse_args()
assert re.fullmatch(r"confirm_repeat96_[1-9][0-9]*",args.stage)
P=O/args.stage;P.mkdir(parents=True,exist_ok=True)
assert not (P/"plan.json").exists()
initial=json.loads((O/"AGGREGATE.json").read_text())
assert not initial["complete"] and initial["failures"]==[{"cores":96,"case":"M_B4_ragged","failed_reps":[0]}]
original=json.loads((O/"confirm/plan.json").read_text())
assert json.loads((O/"confirm/ENVIRONMENT_RESTORED.json").read_text())["complete"]
for name,h in original["hashes"].items():assert sha(R/name)==h,name
archive=O/"FIRST_CONFIRMATION.json"
if not archive.exists():archive.write_bytes((O/"AGGREGATE.json").read_bytes())
assert archive.read_bytes()==(O/"AGGREGATE.json").read_bytes()
plan=copy.deepcopy(original)
plan.update(stage=args.stage,utc=utc(),configs=[{"cores":96,"rep":r} for r in range(3)],selected_by_core={"96":[CASES[4]]},include_amx=True,profile=False,
    repeat_policy="Replace the entire failed geometry/core three-process cohort, including all three arms and all adjacent A/A controls. No fastest replicate selection and no retuning.",
    repeated_cells=[{"cores":96,"case":"M_B4_ragged"}],
    original_campaign="confirm",original_failures=initial["failures"])
extra=[S/"make_repeat_support.py",S/"repeat_prepare.py",S/"repeat_worker.py",S/"repeat_run_campaign.sh",S/"validate_frontend.py",S/"sglang_adapter_tuned.py",
       O/"REPEAT_WORKER_DERIVATION.json",O/"REPEAT_SAME_CLOCK_DIFF.patch",O/"FIRST_CONFIRMATION.json",O/"confirm/plan.json",O/"confirm/ENVIRONMENT_RESTORED.json"]
extra.extend(sorted((O/"confirm").glob("worker_*.json")))
plan["hashes"].update({str(p.relative_to(R)):sha(p) for p in extra})
write(P/"plan.json",plan)
print("FROZEN FULL COHORT REPEAT",args.stage,3,"fresh processes",flush=True)
