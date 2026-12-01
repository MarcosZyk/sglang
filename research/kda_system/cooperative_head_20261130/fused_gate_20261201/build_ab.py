"""Build a one-call raw-gate-to-core A/B wrapper with the real V2 gate stage."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
SERVING = ROOT / "research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp"
source = SERVING.read_text()
start = source.index("struct ForwardWorkspace {")
end = source.index("at::Tensor output_norm_stage(", start)
fragment = source[start:end]
assert "gate_stage(" in fragment and "reserve_forward_workspace(" in fragment
template = (HERE / "gate_core_ab.cpp.in").read_text()
assert template.count("/* GATE_STAGE_FROM_V2 */") == 1
name = "kda_gate_core_ab_20261201"
build = ROOT / ".cache/torch_extensions" / name
build.mkdir(parents=True, exist_ok=True)
generated = build / (name + ".cpp")
generated.write_text(template.replace("/* GATE_STAGE_FROM_V2 */", fragment))
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-std=c++20", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(name=name, sources=[str(generated)], build_directory=str(build),
              extra_cflags=flags, extra_ldflags=["-fopenmp"],
              is_python_module=False, verbose=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt = {
    "serving_source_sha256": sha(SERVING),
    "template_sha256": sha(HERE / "gate_core_ab.cpp.in"),
    "generated_sha256": sha(generated), "binary_sha256": sha(binary),
    "flags": flags,
}
(build / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("GATE_CORE_AB_BUILD_COMPLETE", json.dumps(receipt), flush=True)
