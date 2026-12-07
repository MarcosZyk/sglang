"""Confirm original-GPU local knobs, including physical scratch stride."""
from padded_common import *
import ast
a=argparse.ArgumentParser();a.add_argument("stage",choices=["shortlist","confirm"]);args=a.parse_args()
stage=args.stage;P=O/stage;P.mkdir(parents=True,exist_ok=True)
assert not (P/"plan.json").exists()
for p in S.glob("*.py"):ast.parse(p.read_text())
assert json.loads((O/"VALIDATION_PADDED.json").read_text())["complete"]
files=[S/n for n in ["make_source.py","make_padded_source.py","kda_gpu_tuned.cpp","kda_gpu_tuned_pad.cpp","common.py","padded_common.py","padded_prepare.py","padded_worker.py","padded_run_campaign.sh","cleanup.py","restore_check.py","padded_analyze.py"]]
files.extend([O/n for n in ["BUILD.json","BUILD_PADDED.json","VALIDATION.json","VALIDATION_PADDED.json","SOURCE_DERIVATION.json","PADDING_DERIVATION.json","PARAMETER_ONLY_DIFF.patch","INVERSE_PADDING_ONLY_DIFF.patch","SCREEN_SUMMARY.json","SHORTLIST.json"]])
files.extend([R/"research/kda_system/gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp",
              R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so",
              R/".cache/torch_extensions/kda_cache_20261111/kda_cache.so",
              R/"research/kda_system/balanced_affinity.py",R/".cache/affinity_probe/probe.so",TRACE])
files.extend([O/"screen/plan.json",O/"screen/ENVIRONMENT_RESTORED.json",O/"screen/worker_c64_r0.json"])
if stage=="shortlist":
    shortlist=json.loads((O/"SHORTLIST.json").read_text());bases=list(shortlist["parameters"])
    ranking=json.loads((O/"SCREEN_SUMMARY.json").read_text())["ranking"]
    best128=next(x["parameters"] for x in ranking if x["all_AA_pass"] and x["parameters"]["chunk"]==128)
    if best128 not in bases:bases.append(best128)
    candidates=[dict(p,inverse_padding=pad) for p in bases for pad in [0,16]]
    configs=[{"cores":64,"rep":rep} for rep in range(3)];by_core={"64":TRAIN}
    windows,trials,warmups,limit=7,4,2,.05
    extra_configs=len(bases)
else:
    selection=json.loads((O/"SELECTED_PARAMETERS.json").read_text())
    assert selection["complete"] and selection["frozen_before_final_confirmation"]
    candidates=[selection["parameters"]]
    configs=[{"cores":c,"rep":rep} for rep in range(3) for c in [64,32,48,80,96]]
    by_core={str(c):(CASES if c==64 else [CASES[1],CASES[4]]) for c in [32,48,64,80,96]}
    windows,trials,warmups,limit=11,4,2,.05
    extra_configs=selection["padding_extension_configs"]
    files.extend([O/"SELECTED_PARAMETERS.json",O/"shortlist/plan.json",O/"shortlist/ENVIRONMENT_RESTORED.json"])
    files.extend(sorted((O/"shortlist").glob("worker_*.json")))
plan={"frozen_before_timing":True,"utc":utc(),"stage":stage,"seed":2026111217,
      "parameters":candidates,"grid_size":144,"padding_extension_configs":extra_configs,
      "total_distinct_searched_configs":144+extra_configs,"configs":configs,"selected_by_core":by_core,
      "windows":windows,"trials":trials,"warmups":warmups,"AA_limit":limit,
      "state":"Shared zero FP32 state before each timed call; full-team reset and per-arm warmups outside timing",
      "output":"Fresh zero-initialized BF16 output in all arms",
      "selection":"Two training geometries only; original defaults retained; extend shortlist with padding0/16 and best C128 to cover set-mapping regime",
      "flow":"No inverse elimination, no head-owner state/readout streaming, no producer-specific packing. Same GPU path/barrier rules.",
      "hashes":{str(p.relative_to(R)):sha(p) for p in files}}
write(P/"plan.json",plan);print("FROZEN PADDED",stage,len(candidates),"parameters,",len(configs),"processes",flush=True)
