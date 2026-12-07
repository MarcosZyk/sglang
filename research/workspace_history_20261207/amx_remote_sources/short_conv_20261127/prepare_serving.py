"""Freeze A3B serving convolution factorial from the audited source campaign."""
from pathlib import Path
import argparse, datetime, hashlib, importlib.util, json, shutil, sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SOURCE=ROOT/"reports/kda_system/serving_layer_ablation_20261126/a3b_e2e_v2"
CODE=ROOT/"research/kda_system/short_conv_20261127"
parser=argparse.ArgumentParser()
parser.add_argument("--out",required=True)
parser.add_argument("--smoke",action="store_true")
args=parser.parse_args()
DEST=ROOT/"reports/kda_system/short_conv_20261127"/args.out
assert not DEST.exists()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
source_plan=json.loads((SOURCE/"plan.json").read_text())
assert source_plan["expected_cohorts"]==54 and source_plan["controlled_output_tokens"]==128
assert json.loads((SOURCE/"status.json").read_text())["complete"]
for rel,digest in source_plan["hashes"].items():assert sha(ROOT/rel)==digest,rel
sglang=Path(importlib.util.find_spec("sglang").origin).parent
for rel,digest in source_plan["sglang_source_sha256"].items():assert sha(sglang/rel)==digest,rel
receipt=json.loads((ROOT/".cache/torch_extensions/kda_short_conv_20261127/receipt.json").read_text())
assert receipt["complete"] and sha(ROOT/receipt["binary"])==receipt["binary_sha256"]
assert sha(CODE/"direct_short_conv.cpp")==receipt["source_sha256"]
DEST.mkdir(parents=True)
shutil.copy2(SOURCE/"payload.json",DEST/"payload.json")
shutil.copytree(SOURCE/"plugin",DEST/"plugin")
shutil.copy2(CODE/"serving_runtime.py",DEST/"plugin/full_revalidation_runtime.py")
shutil.copy2(CODE/"direct_short_conv_runtime.py",DEST/"plugin/direct_short_conv_runtime.py")
cases=source_plan["cases"]
reps=3
if args.smoke:
 cases=[case for case in cases if case["case_id"] in ("M_B4_equal","M_B8_equal")]
 reps=1
labels=["reference_A","core_only","conv_only","both","reference_B"]
orders=[]
import random
for rep in range(reps):
 rng=random.Random(20261127+rep)
 shuffled=cases.copy();rng.shuffle(shuffled)
 order=[]
 for case in shuffled:
  middle=["core_only","conv_only","both"];rng.shuffle(middle)
  ranked=["reference_A"]+middle+["reference_B"] if rep%2==0 else ["reference_B"]+middle+["reference_A"]
  order.extend(dict(case=case["case_id"],rep=rep,label=label) for label in ranked)
 orders.append(order)
plan=dict(source_plan)
plan.update(
 utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 source_plan_sha256=sha(SOURCE/"plan.json"),
 cases=cases,labels=labels,orders=orders,
 independent_server_processes=reps,expected_cohorts=reps*len(cases)*len(labels),
 selected_layer="Kimi-Linear-48B-A3B-Instruct decoder layer1",
 only_measured_difference="Factorial KDA recurrence core (tuned GPU-flow CPU port / final AMX) x short convolution (shared CPU correctness bridge / direct W4 CPU op). All other model and service settings shared.",
)
(DEST/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
manifest=dict(
 complete=True,source_campaign=str(SOURCE.relative_to(ROOT)),
 source_plan_sha256=sha(SOURCE/"plan.json"),
 source_payload_sha256=sha(SOURCE/"payload.json"),
 plan_sha256=sha(DEST/"plan.json"),
 direct_conv_binary=receipt,
 new_source_sha256={p.name:sha(p) for p in CODE.glob("*.py")},
 plugin_sha256={p.name:sha(p) for p in (DEST/"plugin").glob("*.py")},
 model_revision=plan["model_revision"],
 sglang_source_sha256=plan["sglang_source_sha256"],
 scope="A3B serving factorial with the same six frozen workloads; main clocks unprofiled; separate in-process module diagnosis after main arms.",
)
(DEST/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print(json.dumps(dict(destination=str(DEST),cases=[c["case_id"] for c in cases],
 labels=labels,reps=reps,expected_cohorts=plan["expected_cohorts"],
 plugin_sha256=manifest["plugin_sha256"]),indent=2))
