"""Consolidate immutable build, unit, and serving correctness receipts in Docker."""
from pathlib import Path
import hashlib
import json

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SRC=ROOT/"research/kda_system/short_conv_support_20261127/unified_operator_20261128"
OUT=ROOT/"reports/kda_system/short_conv_support_20261127/unified_operator_20261128"
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
v1=read(ROOT/".cache/torch_extensions/kda_unified_cpu_20261128/receipt.json")
v2=read(ROOT/".cache/torch_extensions/kda_unified_cpu_v2_20261128/receipt.json")
for r in (v1,v2):
    assert r["complete"] and sha(ROOT/r["binary"])==r["binary_sha256"]
    assert sha(ROOT/r["source"])==r["source_sha256"]
validation=read(OUT/"validation_v2.json")
assert validation["complete"] and validation["binary_sha256"]==v2["binary_sha256"]
assert validation["source_sha256"]==sha(SRC/"validate_v2.py")
assert len(validation["rows"])==16
assert {x["core_variant"] for x in validation["rows"]}=={0,1}
for row in validation["rows"]:
    assert all(row[k]["bitwise"] for k in ("output","conv_state","kda_state"))
    assert len(row["phase_ms"])==5
assert sum(bool(x.get("unprofiled_match")) for x in validation["rows"])==2
names=("shadow_v1","normal_v1","shadow_optimized_v2","normal_optimized_v2")
statuses={name:read(OUT/name/"status.json") for name in names}
for name,st in statuses.items():
    assert st["complete"],name
    assert st["checks"]["one_operator_call_per_layer"],name
    assert st["checks"]["forwards"]==17 and st["checks"]["operator_calls"]==340,name
    assert st["checks"]["kda_layers_per_forward"]==20,name
    assert st["checks"]["prefill_forwards"]==4 and st["checks"]["decode_forwards"]==13,name
    assert st["checks"]["bitwise_shadow_checks"]==(340 if name.startswith("shadow") else 0),name
    assert st["binary_receipt"]["binary_sha256"]==(v2 if "optimized" in name else v1)["binary_sha256"]
    assert len(st["results"])==2 and [r["case"] for r in st["results"]]==["S_B1","M_B4_equal"]
    assert sha(OUT/name/"operator_trace.jsonl")
# The original runtime/runner are retained verbatim for the v1 receipts.
for name in ("shadow_v1","normal_v1"):
    st=statuses[name]
    assert st["source_sha256"]["unified_runtime.py"]==sha(SRC/"unified_runtime_v1.py")
    assert st["source_sha256"]["smoke_serving.py"]==sha(SRC/"smoke_serving_v1.py")
for name in ("shadow_optimized_v2","normal_optimized_v2"):
    st=statuses[name]
    assert st["source_sha256"]["unified_runtime.py"]==sha(SRC/"unified_runtime.py")
    assert st["source_sha256"]["smoke_serving.py"]==sha(SRC/"smoke_serving.py")

def outputs(st):
    return [[item["output_ids"] for item in row["requests"]] for row in st["results"]]
all_outputs={name:outputs(st) for name,st in statuses.items()}
assert all(value==all_outputs[names[0]] for value in all_outputs.values())
receipt={
    "complete":True,
    "scope":"A3B ordinary BF16 prefill/decode; correctness smoke only",
    "model_revision":statuses["normal_optimized_v2"]["model_revision"],
    "image_digest":statuses["normal_optimized_v2"]["image_digest"],
    "builds":{"baseline_v1":v1,"unified_v2":v2},
    "unit_validation":{"cases":16,"variants":[0,1],
                       "bitwise_output_and_states":True,"unprofiled_checks":2},
    "serving":{name:{"forwards":st["checks"]["forwards"],
                     "operator_calls":st["checks"]["operator_calls"],
                     "bitwise_shadow_checks":st["checks"]["bitwise_shadow_checks"],
                     "prefill_forwards":st["checks"]["prefill_forwards"],
                     "decode_forwards":st["checks"]["decode_forwards"]}
               for name,st in statuses.items()},
    "generation_ids_equal_across_all_four_runs":True,
    "output_ids":all_outputs[names[0]],
    "warning":"Smoke timings include instrumentation and/or shadow execution; no performance claim.",
}
(OUT/"final_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("UNIFIED_SYSTEM_AUDIT_COMPLETE",receipt["unit_validation"],flush=True)
