"""Freeze one simple deployable cache design; test it in fresh confirmation runs."""
from common import *
assert Path("/.dockerenv").exists()
screen_names=["screen","screen_v2","screen_v3"];screens={}
for stage in screen_names:
 p=O/stage
 assert json.loads((p/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
 report=json.loads((p/"worker_c64_r0.json").read_text());assert report["complete"] and report["all_AA_pass"]
 screens[stage]=report
for p in [O/"VALIDATION.json",O/"VALIDATION_V2.json",O/"VALIDATION_V3.json"]:assert json.loads(p.read_text())["complete"]
def ratio(rows,a,b):return [r["variants"][a]["median_ms"]/r["variants"][b]["median_ms"] for r in rows]
barrier=ratio(screens["screen_v2"]["rows"],"v1_C32","v2_barrier_C32")
padding=ratio(screens["screen_v3"]["rows"],"cache_v13_C32","cache_v45_C32")
# Materiality rule: adding complexity must improve both search geometries and GM by >3%.
def adopt(rs):return min(rs)>=1. and math.exp(sum(math.log(x) for x in rs)/len(rs))>1.03
assert not adopt(barrier) and not adopt(padding),(barrier,padding)
choice=dict(frozen_before_confirmation=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),module="kda_cache",variant=13,chunk=32,same_chunk_confirmation=64,
 techniques=["eight-register current correction row","register reuse in coefficient construction","direct incoming BF16 operand production","fixed C32 prefill (>16 appended tokens); unchanged SIMD recurrence for <=16"],
 excluded=dict(compiler_barrier=dict(paired_same_C32_ratios=barrier,reason="No consistent material improvement over existing register code"),
               row_padding=dict(paired_same_C32_ratios=padding,reason="Target C32 does not exhibit a beneficial padding regime; padded larger chunks remain inferior configurations")),
 search_geometries=["M_B1","L_B1"],held_out_confirmation_geometries=["S_B1","M_B4_equal","M_B4_ragged"],
 selection_reason="One global C32 configuration, supported by the state-interface/token-pair model and original chunk study, not a per-workload fastest-arm policy. Hold-out geometries and32/48/64/80/96 core budgets validate transfer.",
 baseline="Frozen pinned SGLang GPU KDA dataflow CPU port v5; no ordinary runtime fixes are credited as architectural tuning",
 output_policy="Zero-initialized output in all primary arms; empty/prefault diagnostics are separate",
 final_claim_gate="Three fresh processes, all A/A controls pass; matched complete KDA timings, no multiplication of historical ratios",
 source= json.loads((O/"BUILD.json").read_text())["binaries"]["kda_cache"],
 source_binary_sha256=sha(R/json.loads((O/"BUILD.json").read_text())["binaries"]["kda_cache"]),
 evidence_hashes={str(p.relative_to(R)):sha(p) for stage in screen_names for p in [O/stage/"plan.json",O/stage/"worker_c64_r0.json",O/stage/"ENVIRONMENT_RESTORED.json"]})
assert not (O/"SELECTED_DESIGN.json").exists();write(O/"SELECTED_DESIGN.json",choice);print("DESIGN FROZEN",json.dumps(choice),flush=True)
