"""Standalone build of current native libraries. Docker only."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
assert Path("/.dockerenv").exists(), "Build in the frozen AMX Docker image"
HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
BUILD = PACKAGE / "build/native"
os.environ.setdefault("MAX_JOBS", "2")
import torch
from torch.utils.cpp_extension import load
common = ["-O3", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
recipes = {
    "kda_head_reuse_20261202": ("prefill_private.cpp", common + ["-std=c++20", "-DAMX_KDA_SCRATCH_AUDIT"]),
    "kda_budget_team_20261204": ("prefill_shared.cpp", common + ["-std=c++20", "-DAMX_KDA_SCRATCH_AUDIT", "-fvisibility=hidden"]),
    "kda_state_io_cw_20261202": ("prefill_c64.cpp", common + ["-std=c++20", "-DAMX_KDA_SCRATCH_AUDIT"]),
    "kda_cache_vecnorm": ("reference.cpp", common + ["-std=c++20"]),
    "kda_decode_custom_20261202": ("decode.cpp", common + ["-ffp-contract=off"]),
    "kda_gate_projection": ("decode_projection.cpp", common),
    "kda_short_conv_20261127": ("short_conv.cpp", ["-O3", "-march=native", "-fopenmp"]),
    "kda_short_conv_fused_v2_20261128": ("short_conv_fused.cpp", ["-O3", "-march=native", "-fopenmp"]),
    "kda_paper_gpu_v7_audit": ("gpu_baseline.cpp", common),
    "kda_paper_balanced_20261207": ("graph.cpp", common),
    "kda_float_env": ("float_env.cpp", common),
    "cpu_activation_pool_20261129": ("activation_pool.cpp", ["-O2", "-std=c++20"]),
}
parser = argparse.ArgumentParser()
parser.add_argument("--only", nargs="+", choices=list(recipes) + ["affinity", "moe"])
parser.add_argument("--output-root", type=Path, default=BUILD,
                    help="Build under a separate ignored native directory without replacing validated binaries")
args = parser.parse_args()
BUILD = args.output_root.resolve()
assert BUILD.is_relative_to((PACKAGE / "build/native").resolve()), "Output must stay under build/native"
selected = args.only or list(recipes) + ["affinity", "moe"]
receipt_path = BUILD / "manifest.json"
BUILD.mkdir(parents=True, exist_ok=True)
receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {"libraries": {}}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for name in selected:
    out = BUILD / name
    out.mkdir(parents=True, exist_ok=True)
    if name == "moe":
        subprocess.run([__import__("sys").executable, str(HERE / "build_moe.py")], check=True)
        binary = BUILD / "sgl_moe_workspace_20261129/sgl_moe_workspace_20261129.so"
        receipt["libraries"]["sgl_moe_workspace_20261129"] = {
            "binary_sha256": sha(binary), "builder_sha256": sha(HERE / "build_moe.py")
        }
    elif name == "affinity":
        torchlib = Path(torch.__file__).resolve().parent / "lib"
        for source, target in [("affinity.cpp", out / "affinity.so"),
                               ("affinity_probe.cpp", BUILD / "affinity_probe/probe.so")]:
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["g++", "-O2", "-fPIC", "-shared", "-fopenmp", str(HERE / source),
                            "-L" + str(torchlib), "-Wl,-rpath," + str(torchlib),
                            "-o", str(target)], check=True)
            receipt["libraries"][target.parent.name] = {
                "source_sha256": sha(HERE / source), "binary_sha256": sha(target)
            }
    else:
        source, flags = recipes[name]
        binary = load(name=name, sources=[str(HERE / source)], build_directory=str(out),
                      extra_include_paths=[str(HERE)], extra_cflags=flags,
                      extra_ldflags=["-fopenmp"] if "-fopenmp" in flags else [],
                      is_python_module=name == "cpu_activation_pool_20261129", verbose=True)
        binary = binary.__file__ if name == "cpu_activation_pool_20261129" else binary
        receipt["libraries"][name] = {
            "source_sha256": sha(HERE / source), "binary_sha256": sha(binary), "flags": flags
        }
    receipt.update(torch_version=torch.__version__, builder_sha256=sha(__file__))
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
print("CURRENT_NATIVE_BUILD_COMPLETE", flush=True)
