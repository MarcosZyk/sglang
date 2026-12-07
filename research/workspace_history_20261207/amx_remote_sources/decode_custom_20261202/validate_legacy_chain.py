"""Compare clean Base against the historical active decode for 32 steps. Docker only."""
from common import *
import argparse
p = argparse.ArgumentParser()
p.add_argument("--seed", type=int, default=31)
args = p.parse_args()
os.environ.setdefault("AMX_KDA_AB_CONTROL", "/tmp/decode_legacy_validation_unused")
sys.path.insert(0, str(ROOT / "research/kda_system/gpu_graph_ab_v2_20261201"))
import runtime_ab
runtime_ab.load()  # Load the native historical operator; do not install a serving patch.
records = []
for B in (1, 2, 4, 8, 16):
    for safe in (False, True):
        for dtype in (torch.float32, torch.bfloat16):
            f = fixture(B, args.seed, csdtype=dtype, optional=not safe)
            legacy = fixture(B, args.seed, csdtype=dtype, optional=not safe)
            f["lower"] = legacy["lower"] = -5. if safe else float("nan")
            cu = torch.arange(B + 1, dtype=torch.int32)
            prefix = torch.zeros(B, dtype=torch.int32)
            row = {"B": B, "safe": safe, "conv_dtype": str(dtype), "steps": 32,
                   "output_nrms_max": 0., "output_max_abs": 0.,
                   "state_nrms_max": 0., "state_max_abs": 0.,
                   "conv_bitwise": True, "all_finite": True, "first_failed_step": None}
            for step in range(32):
                run(f, "Base")
                output, _ = torch.ops.kda_graph_ab_v2.forward(
                    legacy["x"], legacy["g"], legacy["b"], legacy["ng"],
                    legacy["cw"], legacy["cb"], legacy["al"], legacy["dt"],
                    legacy["nw"], legacy["nb"], legacy["cs"], legacy["state"], legacy["idx"],
                    cu, prefix, legacy["lower"], legacy["eps"], True, 1, False)
                oe = error(output, f["out"])
                se = error(legacy["state"], f["state"])
                row["output_nrms_max"] = max(row["output_nrms_max"], oe["nrms"])
                row["output_max_abs"] = max(row["output_max_abs"], oe["max_abs"])
                row["state_nrms_max"] = max(row["state_nrms_max"], se["nrms"])
                row["state_max_abs"] = max(row["state_max_abs"], se["max_abs"])
                same_cs = torch.equal(legacy["cs"], f["cs"])
                finite = bool(torch.isfinite(output).all() and torch.isfinite(legacy["state"]).all())
                row["conv_bitwise"] &= same_cs
                row["all_finite"] &= finite
                passed = same_cs and finite and oe["nrms"] < .002 and se["nrms"] < 1e-5
                if not passed and row["first_failed_step"] is None:
                    row["first_failed_step"] = step + 1
            row["pass"] = row["first_failed_step"] is None
            records.append(row)
            print("LEGACY_CHAIN", B, safe, dtype, row["pass"],
                  row["output_nrms_max"], row["state_nrms_max"], flush=True)
dest = ROOT / "reports/kda_system/decode_custom_20261202"
result = {"complete": True, "all_pass": all(r["pass"] for r in records),
          "seed": args.seed, "count": len(records), "records": records,
          "affinity": affinity, "active_slots_only": True,
          "thresholds": {"output_nrms": .002, "state_nrms": 1e-5, "conv_bitwise": True},
          "receipt": json.loads((ROOT / ".cache/torch_extensions/kda_decode_custom_20261202/receipt.json").read_text()),
          "validation_script_sha256": sha(__file__)}
(dest / f"legacy_chain_{args.seed}.json").write_text(json.dumps(result, indent=2) + "\n")
assert result["all_pass"], "Historical 32-step mismatch; inspect the saved evidence."
print("LEGACY_CHAIN_COMPLETE", len(records), flush=True)
