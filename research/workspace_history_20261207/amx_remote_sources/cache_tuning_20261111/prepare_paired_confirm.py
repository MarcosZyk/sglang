"""Repeat only rejected paired cells, with balanced replica order per window."""
from common import *
import ast
assert Path("/.dockerenv").exists()
base=O/"paired";original=json.loads((base/"plan.json").read_text())
assert json.loads((base/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
failed={}
for config in original["configs"]:
 record=json.loads((base/f'worker_c{config["cores"]}_r{config["rep"]}.json').read_text());assert record["complete"]
 for row in record["rows"]:
  if not row["AA_control"]["pass_gate"] or not row.get("GPU_AA_control",{"pass_gate":True})["pass_gate"]:failed.setdefault(config["cores"],set()).add(row["case"]["name"])
assert failed
P=O/"paired_confirm";P.mkdir(exist_ok=True);assert not (P/"plan.json").exists()
selected={str(c):[x for x in original["selected_by_core"][str(c)] if x["name"] in names] for c,names in failed.items()}
files=[S/"prepare_paired_confirm.py",S/"paired_confirm_worker.py",S/"run_paired_confirm.sh"]+[R/name for name in original["hashes"]]+[base/"plan.json",base/"ENVIRONMENT_RESTORED.json"]
for f in files:
 if f.suffix==".py":ast.parse(f.read_text())
plan=dict(original);plan.update(stage="paired_confirm",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=2026111131,selected_by_core=selected,
 configs=[dict(cores=c,rep=r) for r in range(3) for c in sorted(failed)],trials_per_window=8,
 control_design="Same adjacent fresh-state protocol; replica A/B first positions exactly balanced4/4 within each8-trial window, with randomized group order. Order is assigned before timing. Source, allocation/state/warmup policy, and timing boundary unchanged.",
 reason="One paired GPU-reference control failed; repeat every rejected geometry in three fresh processes with better-balanced sampling. All earlier raw results remain intact.",
 hashes={str(f.relative_to(R)):sha(f) for f in files})
write(P/"plan.json",plan);print("BALANCED PAIRED REPEAT",selected,"processes",len(plan["configs"]),flush=True)
