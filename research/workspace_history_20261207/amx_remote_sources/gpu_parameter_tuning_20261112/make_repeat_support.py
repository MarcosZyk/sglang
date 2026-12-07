"""Derive a same-clock worker and lock wrapper for complete rejected-cohort repeats."""
from pathlib import Path
import ast,difflib,hashlib,json
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_parameter_tuning_20261112";O=R/"reports/kda_system/gpu_parameter_tuning_20261112"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=(S/"padded_worker.py").read_text()
new=old.replace('if args.stage=="confirm":','if plan["include_amx"]:').replace('if args.stage=="confirm" and args.cores==64 and args.rep==0:','if plan.get("profile",False) and args.cores==64 and args.rep==0:')
assert new!=old and new.count('if plan["include_amx"]:')==2
ast.parse(new)
target=S/"repeat_worker.py";assert not target.exists();target.write_text(new)
old_run=(S/"padded_run_campaign.sh").read_text()
new_run=old_run.replace('stage="$'+'{1:?screen, shortlist, or confirm}"','stage="$'+'{1:?new repeat campaign directory}"')
new_run=new_run.replace("padded_prepare.py","repeat_prepare.py").replace("padded_worker.py","repeat_worker.py")
needle='while read -r cores rep; do\n'
assert new_run.count(needle)==1
new_run=new_run.replace(needle,'if [[ ! -f reports/kda_system/gpu_parameter_tuning_20261112/SGLANG_FRONTEND_VALIDATION.json ]]; then\n docker exec -e LD_PRELOAD= -u1458538:495 -w/workspace amx-a3b-bench python research/kda_system/gpu_parameter_tuning_20261112/validate_frontend.py\nfi\n'+needle)
runner=S/"repeat_run_campaign.sh";assert not runner.exists();runner.write_text(new_run)
patch=O/"REPEAT_SAME_CLOCK_DIFF.patch"
assert not patch.exists()
patch.write_text("".join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="padded_worker.py",tofile="repeat_worker.py"))+"".join(difflib.unified_diff(old_run.splitlines(keepends=True),new_run.splitlines(keepends=True),fromfile="padded_run_campaign.sh",tofile="repeat_run_campaign.sh")))
record={"complete":True,"original_worker_sha256":sha(S/"padded_worker.py"),"repeat_worker_sha256":sha(target),"original_runner_sha256":sha(S/"padded_run_campaign.sh"),"repeat_runner_sha256":sha(runner),"patch_sha256":sha(patch),"changes":"Campaign path and explicit inclusion of unchanged three arms; no clock, parameters, workload, reset, or trial-order changes. Untimed frontend validation before fresh repeat workers."}
(O/"REPEAT_WORKER_DERIVATION.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(record,indent=2))
