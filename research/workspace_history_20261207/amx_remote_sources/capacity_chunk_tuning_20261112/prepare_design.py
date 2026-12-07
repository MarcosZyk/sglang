"""Freeze occupancy/cache-derived chunk choices before timing."""
from capacity_common import *
import ast
assert not (O/"DESIGN_PLAN.json").exists()
for p in S.glob("*.py"):ast.parse(p.read_text())
caches=[]
for p in Path("/sys/devices/system/cpu/cpu30/cache").glob("index*"):
    caches.append({k:(p/k).read_text().strip() for k in ["level","type","size","number_of_sets","ways_of_associativity","coherency_line_size"]})
l2=next(x for x in caches if x["level"]=="2")
assert l2["size"]=="2048K";l2_bytes=2048*1024
cases,bound=model_cases(l2_bytes)
mem={k:int(v.split()[0])*1024 for k,v in [l.split(":",1) for l in Path("/proc/meminfo").read_text().splitlines()] if k in ["MemTotal","MemAvailable"]}
for case in cases:
    for v in case["variants"]:assert v["peak_memory_bound"]<.4*mem["MemAvailable"],(case["name"],v["id"],v["peak_memory_bound"])
files=[S/"make_source.py",S/"kda_gpu_capacity.cpp",S/"kda_gpu_capacity_profile.cpp",S/"capacity_common.py",S/"prepare_design.py",S/"build.py",O/"SOURCE_DERIVATION.json",
       R/"research/kda_system/gpu_parameter_tuning_20261112/common.py",R/"research/kda_system/gpu_parameter_tuning_20261112/padded_common.py",
       R/"reports/kda_system/gpu_parameter_tuning_20261112/SELECTED_PARAMETERS.json",TRACE]
plan={"complete":True,"frozen_before_timing":True,"utc":utc(),"caches":caches,"memory":mem,"cache_bound_chunk":bound,"cases":cases,
      "geometry_basis":"ServeGen sequence lengths and captured trained layer0 operands; H8 takes a subset of real H32 operands.",
      "policy":"Chunk/head target grid closest to P,2P,4P; short singleton additionally0.5P. Choose smallest16-aligned C producing each closest grid. Cache edge and one adjacent16-token size on each side derive from measured L2 and phase-local arrays. State tiles derive separately from B*H*(128/v).",
      "unchanged_flow":"Full inverse/U/Z, snapshots, independent grids, stock packing and the original NT*H<=256 small-grid rule.",
      "observer":"Eight phase wall times and eight process CPU times. Numerical-core timings exclude observer instrumentation.",
      "hashes":{str(p.relative_to(R)):sha(p) for p in files}}
write(O/"DESIGN_PLAN.json",plan)
print(json.dumps({"cases":len(cases),"configurations":sum(len(c["variants"]) for c in cases),"cache_bound_C":bound,
 "targets":[{"case":c["name"],"heads":c["heads"],"cores":c["cores"],"C":[v["parameters"]["chunk"] for v in c["variants"] if any(x.startswith("target") for x in v["labels"])],
             "actual_prep_jobs":[v["counts"]["jobs"]["inter-coefficients + inverse"] for v in c["variants"] if any(x.startswith("target") for x in v["labels"])]} for c in cases]},indent=2),flush=True)
