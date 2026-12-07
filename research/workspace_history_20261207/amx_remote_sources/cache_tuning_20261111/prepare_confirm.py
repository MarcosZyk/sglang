"""Predeclare fresh repeats for failed controls and the padded-stride diagnosis."""
from common import *
import argparse,ast
assert Path("/.dockerenv").exists()
a=argparse.ArgumentParser();a.add_argument("stage",choices=["final_confirm","padding_confirm"]);args=a.parse_args();stage=args.stage
base=O/"final";original=json.loads((base/"plan.json").read_text())
assert json.loads((base/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
records=[]
for config in original["configs"]:
 p=base/f'worker_c{config["cores"]}_r{config["rep"]}.json'
 record=json.loads(p.read_text());assert record["complete"]
 records.append(record)
P=O/stage;P.mkdir(exist_ok=True);assert not (P/"plan.json").exists()
plan=dict(original);plan.update(stage=stage,seed=2026111121,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),frozen_before_timing=True)
if stage=="final_confirm":
 failed={}
 for record in records:
  c=record["environment"]["cores"]
  for row in record["rows"]:
   if not row["AA_control"]["pass_gate"] or not row.get("GPU_AA_control",{"pass_gate":True})["pass_gate"]:
    failed.setdefault(c,set()).add(row["case"]["name"])
 assert failed,"No failed cell requires repetition."
 selected={str(c):[x for x in original["selected_by_core"][str(c)] if x["name"] in names] for c,names in failed.items()}
 plan.update(selected_by_core=selected,configs=[dict(cores=c,rep=r) for r in range(3) for c in sorted(failed)],windows=15,calls_per_window=12,warmup_calls=6,profile_calls=5,
  repeat_reason="Repeat every rejected geometry in three new processes with more own-arm warmup and longer randomized windows, identically for all implementations. Original measurements and failed controls remain intact.")
else:
 selected={"64":[x for x in original["selected_by_core"]["64"] if x["name"] in ["M_B1","L_B1"]]}
 arms=[dict(name="padded",module="kda_cache_v3",variant=34,chunk=128)]
 profiles=[dict(name="unpadded",module="kda_cache_v3",variant=2,chunk=128),dict(name="padded",module="kda_cache_v3",variant=34,chunk=128)]
 plan.update(selected_by_core=selected,configs=[dict(cores=64,rep=r) for r in range(3)],arms=arms,sensitivity_arms=[],profile_arms=profiles,windows=11,calls_per_window=6,warmup_calls=3,profile_calls=7,
  scope="Matched C128/R64 complete KDA: physical Delta stride512 versus576 bytes only; same zero-initialized output, algorithm and precision. Separate profiles in all three processes measure the solve phase. No full-model/DRAM/cache-counter claim.")
files=[Path(__file__),S/"bench_worker_confirm.py",S/"run_confirm.sh",S/"common.py",S/"common_v2.py",S/"common_v3.py",O/"SELECTED_DESIGN.json"]
files += [R/name for name in original["hashes"]]+[base/"plan.json",base/"ENVIRONMENT_RESTORED.json"]
for f in files:
 if f.suffix==".py":ast.parse(f.read_text())
plan["hashes"]={str(f.relative_to(R)):sha(f) for f in files}
write(P/"plan.json",plan);print("FROZEN",stage,"fresh processes",len(plan["configs"]),"repeated geometry cells",sum(len(selected[str(c["cores"])]) for c in plan["configs"]),flush=True)
