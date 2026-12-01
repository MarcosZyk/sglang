"""Check the complete KDA operator before starting a serving process."""
from pathlib import Path
import hashlib
import json

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
OUT = ROOT / "reports/kda_system/cooperative_head_20261130/e2e"
OUT.mkdir(parents=True, exist_ok=True)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
for rel in (
    ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
    ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
    ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
    ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
    ".cache/torch_extensions/kda_graph_ab_v2_20261201/kda_graph_ab_v2_20261201.so",
    ".cache/torch_extensions/kda_graph_coop_e2e_20261201/kda_graph_coop_e2e_20261201.so",
):
    torch.ops.load_library(str(ROOT / rel))


def difference(a, b):
    d = a.float() - b.float()
    return {"bitwise": bool(torch.equal(a, b)),
            "max_abs": float(d.abs().max()) if d.numel() else 0.0}


def check(name, tokens, heads, decode=False, safe=False):
    torch.manual_seed(99100 + tokens * 10 + heads + int(decode))
    channels = 3 * heads * 128
    mixed = torch.randn(tokens, channels).bfloat16()
    raw_gate = torch.randn(tokens, heads * 128).bfloat16()
    raw_beta = torch.randn(tokens, heads).bfloat16()
    raw_norm_gate = torch.randn(tokens, heads * 128).bfloat16()
    weight = torch.randn(channels, 4) * 0.02
    A_log = torch.randn(heads) * 0.1
    dt_bias = torch.randn(heads * 128) * 0.1
    norm_weight = (torch.randn(128) * 0.05 + 1).bfloat16()
    norm_bias = (torch.randn(128) * 0.01).bfloat16()
    conv_initial = torch.randn(2, channels, 3) * 0.05
    kda_initial = torch.randn(2, heads, 128, 128) * 0.01
    idx = torch.tensor([0], dtype=torch.int32)
    cu = torch.tensor([0, tokens], dtype=torch.int32)
    prefix = torch.tensor([0], dtype=torch.int32)
    begin = (mixed, raw_gate, raw_beta, raw_norm_gate, weight, None,
             A_log, dt_bias, norm_weight, norm_bias)
    end = (idx, cu, prefix, -5.0 if safe else float("nan"), 1e-6, decode)
    arms = []
    for ns, variant in ((torch.ops.kda_graph_ab_v2, 1),
                        (torch.ops.kda_graph_coop_e2e, 2)):
        conv = conv_initial.clone()
        state = kda_initial.clone()
        ns.reserve_forward_workspace(mixed, tokens, heads)
        output, phases = ns.forward(*begin, conv, state, *end, variant, False)
        assert phases is None
        arms.append((output, conv, state))
    ref, got = arms
    errors = {"output": difference(got[0], ref[0]),
              "conv_state": difference(got[1], ref[1]),
              "kda_state": difference(got[2], ref[2])}
    assert all(v["bitwise"] for v in errors.values()), (name, errors)
    print("COOP_GRAPH_PASS", name, flush=True)
    return {"case": name, "tokens": tokens, "heads": heads,
            "decode": decode, "safe_gate": safe, "errors": errors}


rows = [
    check("short_prefill_fallback", 16, 2),
    check("after_chunk", 33, 2),
    check("after_team_window", 257, 2, safe=True),
    check("A3B_full_heads", 1024, 32),
    check("decode", 1, 32, decode=True),
]
binary = ROOT / ".cache/torch_extensions/kda_graph_coop_e2e_20261201/kda_graph_coop_e2e_20261201.so"
result = {"complete": True, "rows": rows,
          "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
          "team_binary_sha256": hashlib.sha256(
              (ROOT / ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so").read_bytes()
          ).hexdigest(),
          "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT / "graph_validation.json").write_text(json.dumps(result, indent=2) + "\n")
print("COOP_GRAPH_VALIDATION_COMPLETE", len(rows), flush=True)
