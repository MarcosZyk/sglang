"""Final integrity/provenance audit of the fair CPU port and shared frontend."""
from pathlib import Path
import ast,datetime,hashlib,json
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v5_20261111";O=R/"reports/kda_system/gpu_naive_port_v5_20261111";B=O/"benchmark"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((B/"plan.json").read_text())
for name,expected in plan["hashes"].items():assert sha(R/name)==expected,name
analysis=json.loads((B/"analysis.json").read_text());assert analysis["complete"] and analysis["all_numerical_checks_passed"] and analysis["all_main64_prefill_controls_passed"]
assert analysis["source_sha256"]==sha(S/"kda_gpu_port_v5.cpp") and analysis["binary_sha256"]==sha(R/".cache/torch_extensions/kda_gpu_port_v5_20261111/kda_gpu_port_v5.so")
frontend=json.loads((O/"SGLANG_FRONTEND_VALIDATION.json").read_text());assert frontend["complete"] and frontend["check_count"]==22
for name,expected in frontend["hashes"].items():assert sha(Path(name) if name.startswith("/") else R/name)==expected,name
assert frontend["frozen_operator_plan_sha256"]==sha(B/"plan.json") and frontend["frozen_numerical_core_sha256"]==analysis["binary_sha256"]
def funcs(p):return {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef)}
old,new=funcs(S/"sglang_runtime.py"),funcs(S/"sglang_runtime_v2.py")
for name in ["execute","prepare","load","cpu_decode"]:assert old[name]==new[name],name
plot=json.loads((B/"PLOT_RECEIPT.json").read_text());assert plot["complete"] and plot["analysis_sha256"]==sha(B/"analysis.json")
for name,expected in plot["outputs"].items():assert sha(R/name)==expected,name
assert plot["plot_source_sha256"]==sha(S/"plot_results.py")
assert json.loads((B/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
record=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),frozen_plan_and_sources_unchanged=True,checks=dict(independent_core=27,stock_primitives=34,shared_adapter=20,real_SGLang_frontend=22),shared_frontend_math_and_gate_preparation_AST_identical=True,frontend_repair="extend returns (output, None); core library and timed boundary unchanged",benchmark=dict(geometry_cells=analysis["geometry_cells"],fresh_processes=analysis["fresh_processes"],accepted_controls=analysis["accepted_cells"],all_five_main_prefill_controls_passed=True,main_prefill_C64_geomean_speedup=analysis["main64_prefill_C64_geomean_speedup"]),scope="CPU-port provenance, numerical/API correctness and result integrity; rejected A/A cells remain unaccepted",hashes={str(p.relative_to(R)):sha(p) for p in [S/"kda_gpu_port_v5.cpp",S/"sglang_runtime_v2.py",Path(__file__),B/"plan.json",B/"analysis.json",O/"SGLANG_FRONTEND_VALIDATION.json",B/"PLOT_RECEIPT.json"]})
(O/"FINAL_AUDIT.json").write_text(json.dumps(record,indent=2)+"\n");print("FINAL CPU PORT AUDIT PASSED",record,flush=True)
