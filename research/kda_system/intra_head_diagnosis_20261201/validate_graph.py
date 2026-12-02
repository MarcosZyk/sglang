"""Check private batching and observer graphs against the frozen full operator."""
from pathlib import Path
import hashlib
import json
import os
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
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
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str, cpus)))
for rel in (
    ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
    ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
    ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_graph_ab_v2_20261201/kda_graph_ab_v2_20261201.so",
    ".cache/torch_extensions/kda_head_diagnostic_20261201/kda_head_diagnostic_20261201.so",
    ".cache/torch_extensions/kda_graph_head_diag_20261201/kda_graph_head_diag_20261201.so",
    ".cache/torch_extensions/kda_graph_head_diag_profile_20261201/kda_graph_head_diag_profile_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))

rows = []
for tokens, heads, decode, safe in (
    (16, 2, False, False), (33, 2, False, False), (257, 2, False, True),
    (1024, 32, False, False), (8192, 32, False, False), (1, 32, True, False),
):
    torch.manual_seed(99100 + tokens*10 + heads + int(decode))
    channels = 3*heads*128
    mixed = torch.randn(tokens, channels).bfloat16()
    raw_gate = torch.randn(tokens, heads*128).bfloat16()
    raw_beta = torch.randn(tokens, heads).bfloat16()
    norm_gate = torch.randn(tokens, heads*128).bfloat16()
    conv_weight = torch.randn(channels, 4)*0.02
    a_log = torch.randn(heads)*0.1
    dt_bias = torch.randn(heads*128)*0.1
    norm_weight = (torch.randn(128)*0.05+1).bfloat16()
    norm_bias = (torch.randn(128)*0.01).bfloat16()
    conv_initial = torch.randn(2, channels, 3)*0.05
    state_initial = torch.randn(2, heads, 128, 128)*0.01
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, tokens], dtype=torch.int32)
    prefix = torch.tensor([0], dtype=torch.int32)
    begin = (mixed, raw_gate, raw_beta, norm_gate, conv_weight, None,
             a_log, dt_bias, norm_weight, norm_bias)
    end = (idx, cu, prefix, -5.0 if safe else float("nan"), 1e-6, decode)

    def run(graph, variant):
        conv = conv_initial.clone()
        state = state_initial.clone()
        graph.reserve_forward_workspace(mixed, tokens, heads)
        out, times = graph.forward(*begin, conv, state, *end, variant, False)
        assert times is None
        return out, conv, state

    ref = run(torch.ops.kda_graph_ab_v2, 1)
    for graph_name in ("kda_graph_head_diag", "kda_graph_head_diag_profile"):
        graph = getattr(torch.ops, graph_name)
        for variant in (2, 3, 4):
            got = run(graph, variant)
            assert all(torch.equal(x,y) for x,y in zip(got, ref)), (tokens, heads, graph_name, variant)
            if graph_name.endswith("profile"):
                workers = graph.take_worker_metrics(got[0])
                if not decode and tokens > 16:
                    assert workers.shape == (64, 16)
                    assert sorted(int(w[0]) for w in workers.tolist()) == sorted(cpus)
            rows.append({
                "tokens": tokens, "heads": heads, "decode": decode, "safe": safe,
                "graph": graph_name, "variant": variant,
                "output_bitwise": True, "conv_state_bitwise": True, "kda_state_bitwise": True,
            })
    print("GRAPH_VALIDATION_CASE", tokens, heads, decode, flush=True)
OUT = ROOT / "reports/kda_system/intra_head_diagnosis_20261201/graph_validation.json"
assert not OUT.exists(), OUT
OUT.write_text(json.dumps({
    "complete": True, "comparisons": len(rows), "rows": rows,
    "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}, indent=2)+"\n")
print("DIAG_GRAPH_VALIDATION_COMPLETE", len(rows), flush=True)
