"""Freeze coarse finite search, shortlist confirmation, or final held-out plan."""
from common import *
import ast
a=argparse.ArgumentParser();a.add_argument("stage",choices=["screen","shortlist","confirm"]);args=a.parse_args()
stage=args.stage;P=O/stage;P.mkdir(parents=True,exist_ok=True)
assert not (P/"plan.json").exists(),"Completed/frozen campaigns must not be overwritten"
for p in S.glob("*.py"):ast.parse(p.read_text())
validation=json.loads((O/"VALIDATION.json").read_text());assert validation["complete"]
files=[S/"make_source.py",S/"kda_gpu_tuned.cpp",S/"build.py",S/"common.py",S/"prepare.py",S/"worker.py",S/"run_campaign.sh",S/"cleanup.py",S/"restore_check.py",S/"analyze.py",
       O/"BUILD.json",O/"VALIDATION.json",O/"SOURCE_DERIVATION.json",O/"PARAMETER_ONLY_DIFF.patch",
       R/"research/kda_system/gpu_naive_port_v5_20261111/kda_gpu_port_v5.cpp",
       R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so",
       R/".cache/torch_extensions/kda_cache_20261111/kda_cache.so",
       R/"research/kda_system/balanced_affinity.py",R/".cache/affinity_probe/probe.so",TRACE]
if stage=="screen":
    candidates=grid();configs=[{"cores":64,"rep":0}]
    by_core={"64":TRAIN};windows,trials,warmups,limit=3,2,1,.10
elif stage=="shortlist":
    shortlist=json.loads((O/"SHORTLIST.json").read_text());assert shortlist["complete"]
    candidates=shortlist["parameters"];configs=[{"cores":64,"rep":rep} for rep in range(3)]
    by_core={"64":TRAIN};windows,trials,warmups,limit=7,4,2,.05
    files.extend([O/"SHORTLIST.json",O/"screen/plan.json",O/"screen/ENVIRONMENT_RESTORED.json",O/"screen/worker_c64_r0.json"])
else:
    selection=json.loads((O/"SELECTED_PARAMETERS.json").read_text());assert selection["complete"] and selection["frozen_before_final_confirmation"]
    candidates=[selection["parameters"]]
    configs=[{"cores":c,"rep":rep} for rep in range(3) for c in [64,32,48,80,96]]
    by_core={str(c):(CASES if c==64 else [CASES[1],CASES[4]]) for c in [32,48,64,80,96]}
    windows,trials,warmups,limit=11,4,2,.05
    files.extend([O/"SELECTED_PARAMETERS.json",O/"shortlist/plan.json",O/"shortlist/ENVIRONMENT_RESTORED.json"])
    files.extend(sorted((O/"shortlist").glob("worker_*.json")))
plan={"frozen_before_timing":True,"utc":utc(),"stage":stage,"seed":2026111209,
      "parameters":candidates,"grid_size":len(grid()),"configs":configs,"selected_by_core":by_core,
      "windows":windows,"trials":trials,"warmups":warmups,"AA_limit":limit,
      "state":"Each timed call starts from shared zero FP32 state; full-team reset and warmups outside timing",
      "output":"Zero-initialized fresh BF16 output for every arm",
      "selection":"One global parameter configuration selected on M_B1/L_B1, then held-out short singleton and both B4 geometries and worker budgets",
      "baseline":"Pinned SGLang GPU-flow CPU port, only chunk/state tile/output tile/generic N-block parameters vary",
      "unchanged":"Inverse construction, table/snapshot materialization, GPU small-grid policy, barriers, separate state/readout graphs, dtypes, standard packing",
      "hashes":{str(p.relative_to(R)):sha(p) for p in files}}
write(P/"plan.json",plan);print("FROZEN",stage,len(candidates),"parameters,",len(configs),"processes",flush=True)
