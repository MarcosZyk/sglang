"""Freeze the repaired GPU-dataflow port and a minimal same-C64 operator comparison."""
from pathlib import Path
import ast,datetime,hashlib,json
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v5_20261111";O=R/"reports/kda_system/gpu_naive_port_v5_20261111";B=O/"benchmark"
B.mkdir(parents=True,exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (B/"plan.json").exists(),"New output directory required for a new campaign"
build=json.loads((O/"build.json").read_text());assert build["complete"] and build["primitive_vector_widths"]==[16,32]
for name,h in build["hashes"].items():assert sha(R/name)==h,name
preflight=json.loads((O/"PREFLIGHT.json").read_text());assert preflight["complete"]
source_hash=sha(S/"kda_gpu_port_v5.cpp");validation_path=O/("validation_"+source_hash[:12]+".json")
validation=json.loads(validation_path.read_text());assert validation["complete"] and validation["check_count"]==27
assert validation["source_sha256"]==source_hash and validation["binary_sha256"]==sha(R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so")
stock=json.loads((O/"STOCK_PRIMITIVES_VALIDATION.json").read_text());assert stock["complete"] and stock["check_count"]==34
adapter=json.loads((O/"ADAPTER_VALIDATION.json").read_text());assert adapter["complete"] and len(adapter["checks"])==20
origin=R/"reports/kda_system/gpu_naive_port_20261111";gpu=json.loads((origin/"GPU_SOURCE_RECEIPT.json").read_text());assert gpu["complete"] and gpu["commit"]=="297e54fd105e974cdf401e5b4d20253a22c16f90"
for entry in gpu["sources"]:assert sha(origin/"gpu_sources"/entry["path"])==entry["sha256"]
primitive=json.loads((origin/"primitive_probe_matched.json").read_text());assert primitive["complete"]
old_path=R/"reports/kda_system/flow_exploration_20261110/final_plan.json";old=json.loads(old_path.read_text())
assert sha(R/".cache/torch_extensions/kda_flow/kda_flow.so")==old["hashes"][".cache/torch_extensions/kda_flow/kda_flow.so"]
src=(S/"kda_gpu_port_v5.cpp").read_text()
for token in ["_mm512","_mm256","kda_flow","blocked_state","paired_weight","pthread_setaffinity","SGLANG_CPU_OMP_THREADS_BIND"]:assert token not in src,token
assert "const bool small_grid=NT*H<=256" in src
for token in ["w.snap","w.delta","w.inv","w.U","w.Z","w.Kend","map2_reduce_all","mm_bf","cpublas::pack"]:assert token in src,token
cases=[c for c in old["prefill_cases"] if c["name"] in ["S_B1","M_B1","L_B1","M_B4_equal","M_B4_ragged"]];assert len(cases)==5
selected={str(c):dict(prefill=[x["name"] for x in cases] if c==64 else ["M_B1","M_B4_ragged"],decode=[1,4,8] if c==64 else [4]) for c in [32,48,64,80,96]}
files=[S/n for n in ["kda_gpu_port_v5.cpp","build.py","validate.py","validate_stock_primitives.py","preflight.py","sglang_runtime.py","validate_adapter.py","BASELINE_CONTRACT.md","SOURCE_MAPPING.md","PORTABILITY_REPAIRS.md","bench_worker.py","prepare_bench.py","cleanup_bench.py","restore_check.py","run_bench.sh","analyze_bench.py"]]
files += [R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so",R/".cache/torch_extensions/kda_gpu_port_v5_20261111/build.ninja",R/".cache/torch_extensions/kda_flow/kda_flow.so",R/".cache/torch_extensions/kda_flow/build.ninja",R/".cache/affinity_probe/probe.so",R/"research/kda_system/balanced_affinity.py",R/"research/kda_system/TIMING_PROTOCOL.md",O/"build.json",O/"PREFLIGHT.json",validation_path,O/"STOCK_PRIMITIVES_VALIDATION.json",O/"ADAPTER_VALIDATION.json",origin/"primitive_probe_matched.json",origin/"GPU_SOURCE_RECEIPT.json",origin/"TORCH_PRIMITIVE_RECEIPT.json",old_path,R/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"]
files += [origin/"gpu_sources"/entry["path"] for entry in gpu["sources"]]
for path in files:
 if path.suffix==".py":ast.parse(path.read_text(),filename=str(path))
plan=dict(frozen_before_timing=True,version="gpu_dataflow_CPU_port_standard_AVX512_BF16_v5",utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=2026111105,
 cores=[32,48,64,80,96],independent_repetitions=3,configs=[dict(cores=c,rep=rep) for rep,order in enumerate([[64,32,96,48,80],[80,48,96,32,64],[64,96,32,80,48]]) for c in order],
 windows=11,prefill_calls=6,decode_calls=160,block_warmup_calls=dict(prefill=2,decode=20),profile_calls=3,prefill_cases=cases,selected_by_core=selected,rotating_state_pools=20,
 expected_worker_runs=15,expected_geometry_cells=20,expected_repeated_comparison_cells=60,trace="reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt",
 phase_names=["Q normalization","K normalization","gate prefix","diagonal coefficients","inter coefficients + inverse (+ small-grid recompute)","large-grid recompute","state recurrence + snapshots","readout"],
 baseline=dict(name="Our CPU port of pinned SGLang GPU FLA/Triton dataflow",commit=gpu["commit"],chunk=64,workspace_reuse=True,core_api="torch.ops.kda_gpu_port_v5.core",official_CPU_implementation=False,primitive_vector_widths=build["primitive_vector_widths"],compile_flags=build["compile_flags"]),
 comparisons=dict(primary="GPU-dataflow CPU port C64 vs AMX redesign C64",sensitivity="C32 arm at64 cores for all five prefill cases; no automatic best-of-two selection",decode="Inherited BV32 four-pass recurrence vs fused SIMD state recurrence; unchanged full model worker team; no caller8 arm"),
 controls=dict(A_A=True,rotated_random_windows=True,reset_and_warmup_outside_timing=True,allocation_and_packing_inside=True,profiling_separate=True,lock_before_standby_pause=True,balanced_actual_workers_required=True,LD_PRELOAD_cleared=True,AA_max_process_deviation_limit=.05),
 conditioning="Before every arm/window:2 own prefill warmups or20 rotating decode warmups, then identical initial-state reset outside timing. Every decode call has a real full-team ATen predecessor/successor.",
 selection_reason="Fixed minimal ServeGen geometry matrix by sequence length, batch size and in-batch length; same-C64 primary at all five core budgets; no selection by observed improvement",
 hashes={str(p.relative_to(R)):sha(p) for p in files},
 scope="Complete KDA numerical-core/operator latency on CPU. ServeGen source-ID token/batch geometries replay trained A3B layer0 operands, not original production text/images. BF16 QKV, activated FP32 gates/beta and canonical FP32 state are shared. Decode uses20 rotating state pools with the full model team. This campaign measures neither GPU hardware latency nor complete-model/E2E SLO throughput.")
(B/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
print("FROZEN FINAL PORT CAMPAIGN",plan["expected_geometry_cells"],"geometry cells,",plan["expected_worker_runs"],"fresh processes,",plan["expected_repeated_comparison_cells"],"repeated geometry cells",flush=True)
