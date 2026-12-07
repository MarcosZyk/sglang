"""Freeze the GPU-source baseline and a minimal paired operator campaign."""
from pathlib import Path
import ast,datetime,hashlib,json,os
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_20261111";O=R/"reports/kda_system/gpu_naive_port_20261111";B=O/"benchmark"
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
files=[S/n for n in ["kda_gpu_port.cpp","build.py","validate.py","BASELINE_CONTRACT.md","SOURCE_MAPPING.md","bench_worker.py","prepare_bench.py","cleanup_bench.py","restore_check.py","run_bench.sh","analyze_bench.py"]]
files += [R/".cache/torch_extensions/kda_gpu_port_20261111/kda_gpu_port.so",R/".cache/torch_extensions/kda_flow/kda_flow.so",R/".cache/torch_extensions/kda_caller_probe_20261110/kda_caller_probe_20261110.so",R/".cache/affinity_probe/probe.so",R/"research/kda_system/balanced_affinity.py",R/"research/kda_system/TIMING_PROTOCOL.md",validation_path,O/"primitive_probe_matched.json",O/"GPU_SOURCE_RECEIPT.json",old_plan_path,R/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"]
files += [O/"gpu_sources"/entry["path"] for entry in gpu["sources"]]
for p in files:
 if p.suffix==".py":ast.parse(p.read_text(),filename=str(p))
if (B/"plan.json").exists():raise AssertionError("Use a new output directory for another accepted campaign")
plan=dict(frozen_before_timing=True,version="gpu_dataflow_naive_vs_AMX_v1",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=2026111101,cores=[32,48,64,80,96],independent_repetitions=3,configs=[dict(cores=c,rep=rep) for rep,order in enumerate([[64,32,96,48,80],[80,48,96,32,64],[64,96,32,80,48]]) for c in order],windows=7,prefill_calls=2,decode_calls=40,profile_calls=3,prefill_cases=cases,scaling_prefill=["M_B1","M_B4_ragged"],decode_batches=[1,4,8],scaling_decode_batches=[4],rotating_state_pools=20,expected_worker_runs=15,expected_geometry_cells=20,expected_repeated_comparison_cells=60,trace="reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt",phase_names=["Q normalization","K normalization","gate prefix","diagonal coefficients","inter coefficients + inverse (+ small-grid recompute)","large-grid recompute","state recurrence + snapshots","readout"],baseline=dict(name="SGLang GPU FLA/Triton-dataflow naive CPU port",commit=gpu["commit"],chunk=64,workspace_reuse=True,core_api="torch.ops.kda_gpu_port.core",official_CPU_implementation=False),comparisons=dict(same_chunk="naive C64 vs AMX C64 with shared activation/output/state/threads",chunk_selection="AMX C64 vs AMX C32",decode_core="GPU-style BV32 CPU port vs SIMD whole-head recurrence using unchanged model team",decode_final="caller8 only for64-thread/H32/B1; all other cases use the same SIMD recurrence"),controls=dict(A_A=True,rotated_random_windows=True,reset_and_warmup_outside_timing=True,allocation_and_packing_inside=True,profiling_separate=True,shared_lock="reports/servegen_evaluation/.pipeline.lock",lock_before_standby_pause=True,balanced_actual_workers_required=True,ld_preload_cleared=True),hashes={str(p.relative_to(R)):sha(p) for p in files},scope="Complete KDA numerical-core timings on CPU, not GPU hardware performance or model/E2E latency. ServeGen source-ID token/batch geometries with replayed real trained A3B layer0 operands; original production text/images are unavailable. Decode uses one-token input and20 rotating state pools, not20 independently captured trained layers. All arms use BF16 QKV, activated FP32 gate/beta, canonical FP32 state and fresh zero-initialized outputs. Primary same-C64 comparison isolates AMX execution redesign; C32 selection and caller8 are separate refinements.")
(B/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
print("FROZEN",plan["expected_geometry_cells"],"geometry cells,",plan["expected_worker_runs"],"fresh processes,",plan["expected_repeated_comparison_cells"],"paired comparison cells",flush=True)
