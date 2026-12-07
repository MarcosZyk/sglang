"""Check W16 cooperative core against W8 on real A3B layer1 input."""
from pathlib import Path
import hashlib
import json
import os
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
TRACE = (ROOT / "reports/kda_system/cooperative_head_20261130/fused_gate_20261201"
         / "capture_20261201T021443Z/raw_a3b_layer1_4096.pt")
sys.path.insert(0, str(ROOT / "research/kda_system"))
from balanced_affinity import cpus_for
cpus = cpus_for(64)
os.sched_setaffinity(0, cpus)
os.environ["OMP_NUM_THREADS"] = "64"
os.environ["MKL_NUM_THREADS"] = "64"
for key in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_WAIT_POLICY"):
    os.environ.pop(key, None)
import torch
import sgl_kernel
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))
binary = ROOT / ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so"
torch.ops.load_library(str(binary))
data = torch.load(TRACE, map_location="cpu", weights_only=False)
T, H, D = data["q"].shape
assert (T, H, D) == (4096, 32, 128)
joined = torch.cat([data[name].reshape(T, H * D) for name in ("q", "k", "v")], dim=1)
q, k, v = (joined.narrow(1, part * H * D, H * D).view(T, H, D) for part in range(3))
gate = (-torch.nn.functional.softplus(
    data["raw_gate"].reshape(T, H, D).float() +
    data["dt_bias"].reshape(1, H, D).float()
) * data["A_log"].reshape(1, H, 1).float().exp()).contiguous()
beta = data["raw_beta"].float().sigmoid().contiguous()
initial = data["initial_state"].clone()
idx = data["idx"].to(torch.int32).contiguous()
cu = data["cu"].to(torch.int32).contiguous()
results = {}
for window in (8, 16):
    state = initial.clone()
    output, returned = torch.ops.kda_cache_team.prefill(
        q, k, v, gate, beta, state, idx, cu, 32, 2, window, 0, 0, 0, True
    )
    assert returned.data_ptr() == state.data_ptr()
    results[window] = (output, state)
out_equal = bool(torch.equal(results[8][0], results[16][0]))
state_equal = bool(torch.equal(results[8][1], results[16][1]))
receipt = {
    "output_bitwise": out_equal,
    "state_bitwise": state_equal,
    "trace_sha256": hashlib.sha256(TRACE.read_bytes()).hexdigest(),
    "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
}
(HERE / "w16_validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
assert out_equal and state_equal, receipt
print("W16_VALIDATION_COMPLETE", receipt, flush=True)
