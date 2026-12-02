"""Check saved provenance, geometry and numerical evidence. Docker only."""
from pathlib import Path
import ast, datetime, hashlib, importlib.util, json
assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
DEST = ROOT / "reports/kda_system/decode_custom_20261202"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())
build = ROOT / ".cache/torch_extensions/kda_decode_custom_20261202"
receipt = read(build / "receipt.json")
assert sha(HERE / "decode.cpp") == receipt["source_sha256"]
assert sha(HERE / "build.py") == receipt["build_sha256"]
assert sha(build / "kda_decode_custom_20261202.so") == receipt["binary_sha256"]
def same_receipt(d):
    assert all(d["receipt"][k] == receipt[k] for k in ("source_sha256", "build_sha256", "binary_sha256"))
pyfiles = [p for p in HERE.rglob("*.py") if "__pycache__" not in p.parts]
for p in pyfiles:
    ast.parse(p.read_text(), filename=str(p))
valid = [read(DEST / f"validation_{seed}.json") for seed in (31, 32, 33)]
for d in valid:
    assert d["complete"] and d["count"] == 229
    same_receipt(d)
cold = [read(DEST / f"{prefix}_{seed}.json") for prefix in ("cold", "cold_active") for seed in (31, 32, 33)]
for d in cold:
    assert d["complete"] and len(d["rows"]) == 414
    assert d["flush_bytes"] > 2 * d["L3_bytes"]
    same_receipt(d)
statuses = [(p, read(p)) for p in sorted((DEST / "serving").glob("main_*/status.json"))]
assert len(statuses) == 3 and sorted(d["seed"] for _, d in statuses) == [0, 1, 2]
nrequests = 0
sglang = Path(importlib.util.find_spec("sglang").origin).parent
for p, d in statuses:
    assert d["complete"] and not d["pilot"]
    assert d["input_length"] == 128 and d["output_tokens"] == 32
    assert len(d["rows"]) == 36 and len(d["pairs"]) == 12 and len(d["detail_rows"]) == 8
    assert all(d["parity"].values())
    same_receipt(d)
    for rel, digest in d["installed_sglang_sha256"].items():
        assert sha(sglang / rel) == digest
    for name in ("run_serving.py", "decode_route.py", "runtime_study.py", "prepare_runtime.py"):
        assert sha(HERE / name) == d["source_sha256"][name], (name, "measured source changed")
    calls = [json.loads(line) for line in (p.parent / "layer_trace.jsonl").read_text().splitlines() if line.strip()]
    for row in d["rows"]:
        B = row["B"]
        assert len(row["requests"]) == B and len(row["output_ids"]) == B
        assert all(len(ids) == 32 for ids in row["output_ids"])
        assert row["workspace_counters_start"] == row["workspace_counters_end"]
        assert sum(row["coverage"]["prefill_tokens"]) == B * 128
        assert row["coverage"]["decode_batches"] == [B] * 31
        rc = [c for c in calls if c["arm"] == row["arm"] and c["case"] == f"B{B}"]
        pre = [c for c in rc if c["mode"] == "EXTEND"]
        dec = [c for c in rc if c["mode"] == "DECODE"]
        assert [c["mode"] for c in rc] == ["EXTEND"] * len(pre) + ["DECODE"] * 31
        assert sum(c["tokens"] for c in pre) == B * 128
        assert all(c["tokens"] == B and c["batch_size"] == B and not c["detail"] for c in dec)
        assert all(c["operator_calls"] == 1 for c in rc)
        assert all(c["decode_timing_boundary"] == "complete_operator_only" for c in dec)
        assert abs(sum(c["operator_wall_ms"] for c in dec) - row["decode_operator_ms"]) < 1e-8
        assert row["metrics"]["decode_kernel_ms"] is None
        assert abs(row["metrics"]["e2e_total_ms"] - row["metrics"]["e2e_prefill_ms"] - row["metrics"]["e2e_decode_ms"]) < 1e-8
        nrequests += B
assert nrequests == 783
chains = [read(DEST / f"legacy_chain_{seed}.json") for seed in (31, 32, 33)]
for d in chains:
    assert d["complete"] and d["count"] == 20
    same_receipt(d)
diagnostic = read(DEST / "legacy_rounding_diagnostic.json")
assert diagnostic["complete"] and diagnostic["matched_conv_state_nrms_max"] < 1e-5
same_receipt(diagnostic)
audit = read(DEST / "implementation_audit.json")
assert audit["source_sha256"] == receipt["source_sha256"]
assert all(not a["tensor_allocation_ops"] for a in audit["allocations"].values())
frozen = DEST / "frozen_inputs"
frozen.mkdir(exist_ok=True)
plan = ROOT / "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4/plan.json"
payload = plan.parent / "payload.json"
(frozen / "plan.json").write_bytes(plan.read_bytes())
pd = read(plan); case = next(x for x in pd["cases"] if x["case_id"] == "S_B1")
source = read(payload)[case["requests"][0]]["input_ids"][:128]
(frozen / "input_ids.json").write_text(json.dumps(source) + "\n")
(frozen / "native_receipt.json").write_bytes((build / "receipt.json").read_bytes())
dependencies = [
    "research/kda_system/balanced_affinity.py",
    "research/kda_system/gpu_graph_ab_v2_20261201/runtime_ab.py",
    "research/kda_system/cooperative_head_20261130/e2e/runtime_coop.py",
    "research/kda_system/cooperative_head_20261130/e2e/plugin/sitecustomize.py",
    "research/kda_system/allocator_reuse_20261129/pool_plugin/pool_runtime.py",
    "research/kda_system/allocator_reuse_20261129/plan.json",
    "research/kda_system/moe_workspace_20261129/runtime.py",
    "research/kda_system/three_step_ablation_20261202/runtime_study.py",
    "research/kda_system/three_step_ablation_20261202/plugin/sitecustomize.py",
    ".cache/torch_extensions/kda_decode_custom_20261202/kda_decode_custom_20261202.so",
    ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
    ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
    ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_graph_ab_v2_20261201/kda_graph_ab_v2_20261201.so",
    ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
    ".cache/torch_extensions/kda_graph_coop_e2e_20261201/kda_graph_coop_e2e_20261201.so",
    ".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so",
    ".cache/torch_extensions/kda_three_step_20261202/kda_three_step_20261202.so",
    ".cache/torch_extensions/cpu_activation_pool_20261129/cpu_activation_pool_20261129.so",
    ".cache/moe_workspace_20261129/build/sgl_moe_workspace_20261129.so",
]
for rel in dependencies:
    assert (ROOT / rel).is_file(), rel
    if rel.endswith(".py"):
        dest = frozen / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((ROOT / rel).read_bytes())
doc_links=[]
import re
for doc in (HERE/"README_CN.md",HERE/"PUBLICATION_CN.md",HERE/"THEORY_CN.md"):
    for target in re.findall(r"\]\(([^)]+)\)",doc.read_text()):
        if "://" in target or target.startswith("#"):
            continue
        resolved=(doc.parent/target.split("#")[0]).resolve()
        relative=resolved.relative_to(HERE) if resolved.is_relative_to(HERE) else None
        if relative is not None and relative.parts[0]=="evidence":
            resolved=DEST/Path(*relative.parts[1:])
        assert resolved.exists(), (str(doc),target)
        doc_links.append({"document":doc.name,"target":target})
result = {
    "complete": True, "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "python_files_parsed": len(pyfiles), "native_receipt": receipt,
    "documentation_links_verified": doc_links,
    "validation_records": sum(d["count"] for d in valid),
    "cold_processes": len(cold), "cold_triplets": sum(len(d["rows"]) for d in cold),
    "model_loads": len(statuses), "main_cohorts": 108, "main_requests": nrequests,
    "output_ids_parity": True, "actual_decode_batches_verified": True, "steady_workspace_growth": False,
    "legacy_chain_sequences": sum(d["count"] for d in chains),
    "strict_legacy_chain_all_pass": all(d["all_pass"] for d in chains),
    "strict_legacy_chain_failed_sequences": [dict(seed=d["seed"], **r) for d in chains for r in d["records"] if not r["pass"]],
    "matched_conv_state_nrms_max": diagnostic["matched_conv_state_nrms_max"],
    "model_revision": statuses[0][1]["model_revision"],
    "image_digest": statuses[0][1]["image_digest"],
    "source_sha256": {str(p.relative_to(HERE)): sha(p) for p in pyfiles + [HERE / "decode.cpp"]},
    "dependency_sha256": {rel: sha(ROOT / rel) for rel in dependencies},
    "input_payload_sha256": sha(payload),
    "scope": "Evidence/provenance checks passed; strict legacy numerical mismatches and A/A performance failures remain explicit."
}
(DEST / "publication_check.json").write_text(json.dumps(result, indent=2) + "\n")
inventory = [{"path": str(p.relative_to(DEST)), "bytes": p.stat().st_size, "sha256": sha(p)}
             for p in sorted(DEST.rglob("*")) if p.is_file() and p.name != "evidence_manifest.json"]
(DEST / "evidence_manifest.json").write_text(json.dumps(inventory, indent=2) + "\n")
print("PUBLICATION_CHECK_COMPLETE", result["main_cohorts"], nrequests,
      "strict_legacy_all_pass", result["strict_legacy_chain_all_pass"], flush=True)
