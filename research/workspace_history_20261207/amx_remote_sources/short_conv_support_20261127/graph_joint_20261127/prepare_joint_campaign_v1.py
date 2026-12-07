"""Freeze a fair A3B GPU-flow CPU-port vs AMX core comparison with common gate/conv engineering."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
SOURCE=ROOT/"reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4"
CODE=ROOT/"research/kda_system/short_conv_support_20261127/graph_joint_20261127"
DEST=ROOT/"reports/kda_system/short_conv_support_20261127/graph_joint_fair_v1"
assert not DEST.exists()

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

old_manifest=json.loads((SOURCE/"manifest.json").read_text())
old_plan=json.loads((SOURCE/"plan.json").read_text())
assert old_manifest["complete"]
assert sha(SOURCE/"plan.json")==old_manifest["plan_sha256"]
assert sha(SOURCE/"payload.json")==old_manifest["source_payload_sha256"]
for name,digest in old_manifest["plugin_sha256"].items():
    assert sha(SOURCE/"plugin"/name)==digest,name
for receipt in old_manifest["conv_binaries"].values():
    assert sha(ROOT/receipt["source"])==receipt["source_sha256"]
    assert sha(ROOT/receipt["binary"])==receipt["binary_sha256"]
labels=["reference_A","alternate_gate","amx_alternate_gate","amx_core","reference_B"]
case_ids=("M_B4_equal","M_B1")
cases=[x for x in old_plan["cases"] if x["case_id"] in case_ids]
assert len(cases)==2
cases_by_id={x["case_id"]:x for x in cases}
orders=[]
middle=(
    ("alternate_gate","amx_alternate_gate","amx_core"),
    ("amx_core","alternate_gate","amx_alternate_gate"),
    ("amx_alternate_gate","amx_core","alternate_gate"),
)
for rep in range(3):
    order=[]
    case_order=case_ids if rep!=1 else case_ids[::-1]
    for case_id in case_order:
        bracket=("reference_A",)+middle[rep]+("reference_B",) if rep!=1 else (
            "reference_B",)+middle[rep]+("reference_A",)
        order.extend(dict(case=case_id,rep=rep,label=label) for label in bracket)
    orders.append(order)
DEST.mkdir(parents=True)
shutil.copy2(SOURCE/"payload.json",DEST/"payload.json")
shutil.copytree(SOURCE/"plugin",DEST/"plugin",
                ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
shutil.copy2(CODE/"graph_joint_serving_runtime_v1.py",DEST/"plugin/full_revalidation_runtime.py")
plan=dict(old_plan)
plan.update(
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_plan_sha256=sha(SOURCE/"plan.json"),
    cases=cases,labels=labels,orders=orders,
    independent_server_processes=3,
    expected_cohorts=30,
    case_shape_warmup_output_tokens=8,
    expected_case_shape_warmups=30,
    selected_layer="Kimi-Linear-48B-A3B-Instruct decoder layer1",
    only_measured_difference=(
        "Reference A/B: parameter-tuned competent GPU-flow CPU port plus common direct "
        "W4/v5 convolution and diagnostic-selected gate policy: original for M_B1, "
        "owned-storage prefill for M_B4_equal, original for all decode. amx_core changes "
        "only recurrence. alternate_gate and amx_alternate_gate use the opposite prefill "
        "gate policy for engineering ablation."
    ),
)
(DEST/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
source_files=("prepare_joint_campaign_v1.py","run_joint_campaign_v1.py",
              "graph_joint_serving_runtime_v1.py","analyze_joint_campaign_v1.py")
manifest=dict(
    complete=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    source_campaign=str(SOURCE.relative_to(ROOT)),
    source_manifest_sha256=sha(SOURCE/"manifest.json"),
    source_plan_sha256=sha(SOURCE/"plan.json"),
    source_payload_sha256=sha(SOURCE/"payload.json"),
    payload_sha256=sha(DEST/"payload.json"),
    plan_sha256=sha(DEST/"plan.json"),
    code_sha256={name:sha(CODE/name) for name in source_files},
    plugin_sha256={p.name:sha(p) for p in sorted((DEST/"plugin").glob("*.py"))},
    conv_binaries=old_manifest["conv_binaries"],
    model_revision=plan["model_revision"],
    sglang_source_sha256=plan["sglang_source_sha256"],
    scope="Two existing A3B workloads, three independent model loads, 30 main cohorts, seven metrics. Common shape-aware gate policy and common short convolution.",
)
(DEST/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
print("JOINT_CAMPAIGN_PREPARED",json.dumps(dict(destination=str(DEST),labels=labels,
      cases=case_ids,reps=3,expected_cohorts=30,manifest_sha256=sha(DEST/"manifest.json"))),flush=True)
