"""Freeze the common fresh-state, adjacent-control protocol across all configurations."""
from common import *
import ast
assert Path("/.dockerenv").exists()
base=O/"final";original=json.loads((base/"plan.json").read_text())
assert json.loads((base/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
P=O/"paired";P.mkdir(exist_ok=True);assert not (P/"plan.json").exists()
files=[S/"prepare_paired.py",S/"paired_worker.py",S/"run_paired.sh"]+[R/name for name in original["hashes"]]
for f in files:
 if f.suffix==".py":ast.parse(f.read_text())
plan=dict(original);plan.update(stage="paired",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=2026111129,windows=11,trials_per_window=6,warmup_calls_per_timed_call=2,
 state_condition="Every timed call starts from the same zero canonical state. Its own two warmups and full-team ATen state reset are outside timing. Real allocations/packing/normalization/state update remain inside.",
 control_design="Adjacent identical-path replica pairs, with their order randomized before clocks; group order randomized each trial. Baseline and candidate identities are fixed. All raw labels, times and adjacent-pair deviations are retained.",
 reason="Check request-level prefill under fresh initial memory, and reduce temporal drift between separated reference A/A blocks. Previous block/continued-state results remain separate evidence.",
 hashes={str(f.relative_to(R)):sha(f) for f in files},scope="Complete KDA numerical operator for a fresh-state prefill on ServeGen-derived trained A3B operand geometries. Same full-team state reset precedes every implementation. Adjacent randomized same-path A/A controls; separate profiling DSO. No full-model or GPU-device latency claim.")
write(P/"plan.json",plan);print("PAIRED PLAN FROZEN",len(plan["configs"]),"fresh processes,",sum(len(plan["selected_by_core"][str(x["cores"])]) for x in plan["configs"]),"repeated geometry cells",flush=True)
