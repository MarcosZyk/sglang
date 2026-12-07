"""Freeze the GPU-source baseline and a minimal paired operator campaign."""
from pathlib import Path
import ast,datetime,hashlib,json,os
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_20261111";O=R/"reports/kda_system/gpu_naive_port_20261111";B=O/"benchmark_verify"
B.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
build=json.loads((O/"build.json").read_text());assert build["complete"]
for name,h in build["hashes"].items():assert sha(R/name)==h,name
source_hash=sha(S/"kda_gpu_port.cpp")
validation_path=O/("validation_"+source_hash[:12]+".json")
validation=json.loads(validation_path.read_text())
assert validation["complete"] and validation["check_count"]==27 and validation["source_sha256"]==source_hash and validation["binary_sha256"]==sha(R/".cache/torch_extensions/kda_gpu_port_20261111/kda_gpu_port.so")
primitive=json.loads((O/"primitive_probe_matched.json").read_text());assert primitive["complete"]
gpu=json.loads((O/"GPU_SOURCE_RECEIPT.json").read_text());assert gpu["complete"] and gpu["commit"]=="297e54fd105e974cdf401e5b4d20253a22c16f90"
for entry in gpu["sources"]:assert sha(O/"gpu_sources"/entry["path"])==entry["sha256"]
src=(S/"kda_gpu_port.cpp").read_text()
for excluded in ["_mm512","_mm256","kda_flow","blocked_state","paired_weight","pthread_setaffinity","SGLANG_CPU_OMP_THREADS_BIND"]:
 assert excluded not in src,excluded
assert "const bool small_grid=NT*H<=256" in src
for token in ["w.snap","w.delta","w.inv","w.U","w.Z","w.Kend"]:assert token in src,token
old_plan_path=R/"reports/kda_system/flow_exploration_20261110/final_plan.json"
old=json.loads(old_plan_path.read_text())
assert sha(R/".cache/torch_extensions/kda_flow/kda_flow.so")==old["hashes"][".cache/torch_extensions/kda_flow/kda_flow.so"]
cases=[c for c in old["prefill_cases"] if c["name"] in ["S_B1","M_B1","L_B1","M_B4_equal","M_B4_ragged"]]
assert len(cases)==5
files=[S/n for n in ["kda_gpu_port.cpp","build.py","validate.py","BASELINE_CONTRACT.md","SOURCE_MAPPING.md","bench_verify_worker.py","prepare_verify.py","cleanup_verify.py","restore_verify.py","run_verify.sh","analyze_verify.py"]]
files += [R/".cache/torch_extensions/kda_gpu_port_20261111/kda_gpu_port.so",R/".cache/torch_extensions/kda_flow/kda_flow.so",R/".cache/torch_extensions/kda_caller_probe_20261110/kda_caller_probe_20261110.so",R/".cache/affinity_probe/probe.so",R/"research/kda_system/balanced_affinity.py",R/"research/kda_system/TIMING_PROTOCOL.md",validation_path,O/"primitive_probe_matched.json",O/"GPU_SOURCE_RECEIPT.json",old_plan_path,R/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"]
files += [O/"gpu_sources"/entry["path"] for entry in gpu["sources"]]
for p in files:
 if p.suffix==".py":ast.parse(p.read_text(),filename=str(p))
if (B/"plan.json").exists():raise AssertionError("Use a new output directory for another accepted campaign")
original=O/"benchmark"
prior_plan=json.loads((original/"plan.json").read_text());prior=json.loads((original/"analysis.json").read_text())
assert prior["complete"] and prior["fresh_processes"]==15
for name,h in prior_plan["hashes"].items():assert sha(R/name)==h,name
selected={}
for cell in prior["cells"]:
 if not cell["accepted_relative_comparison"] or cell["cores"]==64:
  entry=selected.setdefault(str(cell["cores"]),dict(prefill=[],decode=[]))
  if cell["boundary"]=="complete_prefill_KDA":entry["prefill"].append(cell["case"])
  else:entry["decode"].append(cell["B"])
assert sum(len(x["prefill"])+len(x["decode"]) for x in selected.values())==14
files += [original/"plan.json",original/"analysis.json"]
plan=dict(prior_plan)
plan.update(frozen_before_timing=True,version="unchanged_port_matched_block_confirmation_v1",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 cores=[48,64,80,96],configs=[dict(cores=c,rep=rep) for rep,order in enumerate([[64,48,96,80],[80,96,48,64],[64,80,48,96]]) for c in order],
 windows=9,prefill_calls=8,decode_calls=120,block_warmup_calls=dict(prefill=2,decode=20),selected_by_core=selected,
 expected_worker_runs=12,expected_geometry_cells=14,expected_repeated_comparison_cells=42,
 conditioning="Before each timed arm/window, run2 untimed prefill calls or20 rotating decode calls, then reset the same initial state outside timing. Adjacent full-team ATen predecessor/successor still surrounds each decode call. No kernel, binary, precision, core binding or output semantics change.",
 selection_reason="Full64-core main matrix for a coherent confirmation plus every scaling cell rejected by original prespecified5% A/A gate; no selection by performance gain.",
 original_campaign_plan_sha256=sha(original/"plan.json"),original_analysis_sha256=sha(original/"analysis.json"),
 hashes={str(p.relative_to(R)):sha(p) for p in files},
 scope=prior_plan["scope"]+" Confirmation uses unchanged binaries and matched per-block warmups; it is a separate campaign, not merged raw samples.")
(B/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
print("FROZEN CONFIRMATION",plan["expected_geometry_cells"],"geometry cells,",plan["expected_worker_runs"],"fresh processes,",plan["expected_repeated_comparison_cells"],"paired comparison cells",flush=True)
