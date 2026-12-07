"""Freeze the original six ServeGen cases for final AMX versus tuned-port serving."""
from pathlib import Path
import datetime, hashlib, importlib.util, json, os, shutil
assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = ROOT / "research/kda_system/serving_layer_ablation_20261126"
OLD = ROOT / "reports/kda_system/servegen_minimal_v2_20261110"
D = ROOT / os.environ.get("AMX_E2E_OUT", "reports/kda_system/serving_layer_ablation_20261126/a3b_e2e_v1")
assert not D.exists(), "Use a fresh report directory"
D.mkdir(parents=True)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+"\n")
old = json.loads((OLD / "plan.json").read_text())
payload = OLD / "payload.json"
assert old["expected_cohorts"] == 54 and len(old["cases"]) == 6 and len(old["orders"]) == 3
assert old["labels"] == ["fixed_A", "fixed_B", "fixed_optimized"]
shutil.copy2(payload, D / "payload.json")
plugin = D / "plugin"
plugin.mkdir()
for name in ("sitecustomize.py", "fp32_conv.py", "resident_bridge_v3.py"):
    shutil.copy2(OLD / "plugin" / name, plugin / name)
for name in ("kda_runtime.py", "full_revalidation_runtime.py"):
    shutil.copy2(HERE / name, plugin / name)
selected = ROOT / "reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json"
params = json.loads(selected.read_text())
tuned = ROOT / ".cache/torch_extensions/kda_gpu_tuned_pad_20261112/kda_gpu_tuned_pad.so"
final = ROOT / ".cache/torch_extensions/kda_cache_20261111/kda_cache.so"
assert sha(tuned) == params["binary_sha256"]
assert sha(final) == "e2e8ee20ca64c0fc09f5bd1015ecaaf4ec628524fbf61529f513427e4cc31bee"
sg = Path(importlib.util.find_spec("sglang").origin).parent
for rel, digest in old["sglang_source_sha256"].items():
    assert sha(sg / rel) == digest, rel
files = [
    HERE / "prepare_serving.py",
    HERE / "campaign_serving.py",
    HERE / "analyze_serving.py",
    HERE / "kda_runtime.py",
    HERE / "full_revalidation_runtime.py",
    HERE / "run_serving.sh",
    ROOT / "research/kda_system/balanced_affinity.py",
    ROOT / "research/kda_system/gpu_naive_port_v5_20261111/sglang_runtime_v2.py",
    ROOT / "research/kda_system/gpu_parameter_tuning_20261112/sglang_adapter_tuned.py",
    ROOT / "research/kda_system/cache_tuning_20261111/kda_cache.cpp",
    ROOT / "research/kda_system/gpu_parameter_tuning_20261112/kda_gpu_tuned_pad.cpp",
    tuned, final, selected, D / "payload.json",
] + list(plugin.glob("*.py"))
for path in files:
    assert path.exists(), path
plan = dict(old)
plan.update(
    frozen_before_new_timing=True,
    utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    predecessor_plan_sha256=sha(OLD / "plan.json"),
    selection_basis="Exact six previously frozen ServeGen-derived text geometries and source IDs; no new workloads selected.",
    only_measured_difference="Frozen parameter-tuned GPU-flow CPU KDA port C64/V64 versus final AMX owner/direct-solve C32/mode7/cache variant13. Both use the same SGLang model, gate preparation, common fixes, AMX matrix support, worker placement, request IDs and scheduler.",
    selected_layer="Kimi-Linear-48B-A3B-Instruct decoder layer1, the first KDA/MoE layer; lightweight in-situ inclusive layer and KDA clocks accompany every actual forward.",
    scope="Complete trained Kimi-Linear-48B-A3B-Instruct SGLang CPU serving on six retained ServeGen-derived token geometries. Three independent model loads, rotated paired baseline A/A and final AMX candidate, fixed 128 generated tokens, exact actual execution-plan and output-ID checks. In-situ selected-layer clocks are not standalone layer calls. No native image input.",
    hashes={str(path.relative_to(ROOT)): sha(path) for path in files},
)
write(D / "plan.json", plan)
print("FROZEN FINAL SERVING PLAN", str(D.relative_to(ROOT)), len(plan["cases"]), "cases", plan["expected_cohorts"], "cohorts", flush=True)
