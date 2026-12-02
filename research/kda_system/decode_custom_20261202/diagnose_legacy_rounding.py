"""Isolate the saved historical-chain discrepancy without changing kernels. Docker only."""
from common import *
os.environ.setdefault("AMX_KDA_AB_CONTROL", "/tmp/decode_rounding_diagnostic_unused")
sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_ab_v2_20261201"))
import runtime_ab
runtime_ab.load()
B = 16
f = fixture(B, 31, csdtype=torch.float32, optional=False)
old = fixture(B, 31, csdtype=torch.float32, optional=False)
f["lower"] = old["lower"] = -5.
conv_shadow = f["initial_cs"].clone()
matched_state = f["initial_state"].clone()
cw = f["cw"].transpose(0, 1).contiguous()
cb = torch.empty(0, dtype=torch.float32)
cu = torch.arange(B + 1, dtype=torch.int32)
prefix = torch.zeros(B, dtype=torch.int32)
indices = f["idx"].int()
gate = (-5. * ((f["g"].float().view(B, 32, 128) + f["dt"].view(1, 32, 128))
              * f["al"].exp().view(1, 32, 1)).sigmoid()).contiguous()
beta = f["b"].float().sigmoid().contiguous()
rows = []
for step in range(32):
    history = f["cs"][f["idx"]].double()
    val = (history * f["cw"][:, :3].double()).sum(2) + f["x"].double() * f["cw"][:, 3].double()
    oracle_fp64 = val * val.sigmoid()
    oracle = oracle_fp64.bfloat16()
    run(f, "Base")
    output, _ = torch.ops.kda_graph_ab_v2.forward(
        old["x"], old["g"], old["b"], old["ng"], old["cw"], old["cb"], old["al"], old["dt"],
        old["nw"], old["nb"], old["cs"], old["state"], old["idx"], cu, prefix, -5., f["eps"], True, 1, False)
    old_qkv = torch.ops.kda_short_conv.decode(f["x"], cw, cb, conv_shadow, f["idx"], 256)
    qkv = f["qkv"]
    # Keep the historical gate/norm/recurrence, change only its conv BF16 input.
    q = qkv[:, :4096].view(B, 32, 128)
    k = qkv[:, 4096:8192].view(B, 32, 128)
    v = qkv[:, 8192:].view(B, 32, 128)
    torch.ops.kda_cache_vecnorm.reference(q, k, v, gate, beta, matched_state, indices, cu, 32, 2, 447)
    positions = (qkv != old_qkv).nonzero()
    examples = []
    for n, c in positions[:16].tolist():
        a, b = float(qkv[n, c]), float(old_qkv[n, c])
        truth = float(oracle_fp64[n, c])
        examples.append({"request": n, "channel": c, "head": c % 4096 // 128,
                         "part": ("q", "k", "v")[c // 4096], "Base": a, "Legacy": b,
                         "FP64_silu": truth, "BF16_midpoint": (a + b) / 2,
                         "distance_to_midpoint": truth - (a + b) / 2,
                         "FP64_rounded": float(oracle[n, c])})
    rows.append({"step": step + 1, "conv_changed_elements": len(positions),
                 "base_conv_vs_fp64": error(qkv, oracle),
                 "legacy_conv_vs_fp64": error(old_qkv, oracle),
                 "state_legacy_vs_base": error(old["state"], f["state"]),
                 "state_legacy_with_base_conv_vs_base": error(matched_state, f["state"]),
                 "examples": examples})
    print("ROUNDING_DIAGNOSTIC", step + 1, len(positions),
          rows[-1]["state_legacy_vs_base"]["nrms"],
          rows[-1]["state_legacy_with_base_conv_vs_base"]["nrms"], flush=True)
result = {"complete": True, "seed": 31, "B": B, "safe": True, "conv_dtype": "torch.float32",
          "rows": rows,
          "matched_conv_state_nrms_max": max(r["state_legacy_with_base_conv_vs_base"]["nrms"] for r in rows),
          "original_state_nrms_max": max(r["state_legacy_vs_base"]["nrms"] for r in rows),
          "receipt": json.loads((ROOT / ".cache/torch_extensions/kda_decode_custom_20261202/receipt.json").read_text()),
          "diagnostic_script_sha256": sha(__file__)}
dest = ROOT / "reports/kda_system/decode_custom_20261202/legacy_rounding_diagnostic.json"
dest.write_text(json.dumps(result, indent=2) + "\n")
print("ROUNDING_DIAGNOSTIC_COMPLETE", result["original_state_nrms_max"],
      result["matched_conv_state_nrms_max"], flush=True)
