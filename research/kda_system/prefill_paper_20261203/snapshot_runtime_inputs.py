"""Freeze text inputs of the actual serving route; never rebuild timed kernels."""
from pathlib import Path
import hashlib, json, os, re
assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
DEST = HERE / "frozen_runtime_inputs"
status = json.loads(next((ROOT / "reports/kda_system/prefill_paper_20261203/serving").glob("main_0_*/status.json")).read_text())
spare = os.sched_getaffinity(0) - set(status["launch_workers"]["worker_cpus"])
if spare:
    os.sched_setaffinity(0, spare)
seeds = [
    "research/kda_system/balanced_affinity.py",
    "research/kda_system/gpu_graph_ab_v2_20261201/runtime_ab.py",
    "research/kda_system/cooperative_head_20261130/e2e/runtime_coop.py",
    "research/kda_system/cooperative_head_20261130/e2e/plugin/sitecustomize.py",
    "research/kda_system/allocator_reuse_20261129/pool_plugin/pool_runtime.py",
    "research/kda_system/allocator_reuse_20261129/plan.json",
    "research/kda_system/moe_workspace_20261129/runtime.py",
    "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4/plan.json",
    "reports/kda_system/short_conv_support_20261127/a3b_common_conv_warm_v4/payload.json",
    "research/kda_system/prefill_paper_20261203/paper_runtime.py",
    "research/kda_system/prefill_paper_20261203/build.py",
]
pending = [ROOT / rel for rel in seeds]
pending += list((ROOT / ".cache/affinity_probe").glob("*.cpp"))
pending += list((ROOT / ".cache/affinity_probe").glob("*.c"))
seen = set()
native = {}
def remember_native(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if path in native:
        return
    assert path.is_file(), path
    native[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    for p in path.parent.iterdir():
        if p.is_file() and p.suffix in (".cpp", ".c", ".h", ".hpp", ".inc", ".json", ".ninja"):
            pending.append(p)
remember_native(ROOT / ".cache/affinity_probe/probe.so")
records = []
while pending:
    p = pending.pop()
    if p in seen:
        continue
    seen.add(p)
    assert p.is_file() and ROOT in p.parents, p
    body = p.read_bytes()
    text = body.decode("utf-8")
    rel = p.relative_to(ROOT)
    target = DEST / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    records.append({"restore_path": str(rel), "snapshot_path": str(target.relative_to(HERE)),
                    "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)})
    for library in re.findall(r"\.cache/[^\s\"']+?\.so", text):
        remember_native(ROOT / library)
    if p.suffix == ".ninja":
        for src in re.findall(r"^build .+?: compile (.+)$", text, flags=re.MULTILINE):
            source = Path(src.strip())
            if not source.is_absolute():
                source = p.parent / source
            if source.is_file() and ROOT in source.parents:
                pending.append(source)
    if p.suffix in (".cpp", ".c", ".h", ".hpp", ".inc"):
        for include in re.findall(r'^\s*#include\s+"([^"]+)"', text, flags=re.MULTILINE):
            header = p.parent / include
            if header.is_file() and ROOT in header.parents:
                pending.append(header)
result = {
    "files": sorted(records, key=lambda r: r["restore_path"]),
    "native_binaries": {str(p.relative_to(ROOT)): digest for p, digest in sorted(native.items())},
    "image_digest": status["image_digest"], "model_revision": status["model_revision"],
    "scope": "Serving adapters, affinity probe, fixtures and text build/source inputs reachable from native library paths. Installed SGLang/Torch and model weights remain prerequisites. Binaries and captured tensors stay on AMX server.",
    "helper_cpus": sorted(os.sched_getaffinity(0)),
}
(DEST / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
print("PAPER_RUNTIME_INPUTS_FROZEN", len(records), "text files", len(native), "native hashes", flush=True)
