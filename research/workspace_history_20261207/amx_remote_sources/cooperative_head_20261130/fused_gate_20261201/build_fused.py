"""Generate isolated gate-fused cooperative head from the frozen team graph."""
from pathlib import Path
import hashlib
import json
import os
import sys

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
BASE = ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201"
SOURCE = BASE / "kda_cache_vecnorm.cpp"
HELPER = BASE / "cache_helpers.inc"
TEAM = ROOT / "research/kda_system/cooperative_head_20261130/cooperative_head.inc"
assert SOURCE.exists() and HELPER.exists() and TEAM.exists()
source = SOURCE.read_text()
registration = "TORCH_LIBRARY(kda_cache_vecnorm,m){"
assert source.count(registration) == 1
prefix, suffix = source.split(registration, 1)
assert "TORCH_LIBRARY_IMPL(kda_cache_vecnorm,CPU,m)" in suffix
candidate = TEAM.read_text()
assert candidate.count("kda_cache_team") >= 5
candidate = candidate.replace("kda_cache_team", "kda_cache_fused_gate")

def replace_once(old, new):
    global candidate
    count = candidate.count(old)
    assert count == 1, (old, count)
    candidate = candidate.replace(old, new)

replace_once("  alignas(64) float tail[D];\n};",
             "  alignas(64) float tail[D];\n  alignas(64) float beta[C];\n};")
start = candidate.index("inline void prepare(")
end = candidate.index("inline void solve32(", start)
candidate = candidate[:start] + (HERE / "fused_prepare.inc").read_text() + "\n" + candidate[end:]
replace_once("BF* op,float* state,const BF* vp,const float* bet,",
             "BF* op,float* state,const BF* vp,")
replace_once("  const float* beta=bet+start*H;", "  const float* beta=p.beta;")
replace_once("values,beta,m,C,vs,H,h", "values,beta,m,C,vs,1,0")
assert candidate.count("values,beta,m,vs,H,h") == 2
candidate = candidate.replace("values,beta,m,vs,H,h", "values,beta,m,vs,1,0")
old_sig = "const at::Tensor& g,const at::Tensor& beta,const at::Tensor& states,"
new_sig = ("const at::Tensor& g,const at::Tensor& beta,\n"
           "                   const at::Tensor& A_log,const at::Tensor& dt_bias,\n"
           "                   double lower_bound,const at::Tensor& states,")
assert candidate.count(old_sig) == 3
candidate = candidate.replace(old_sig, new_sig)
replace_once(
    "g.device().is_cpu()&&beta.device().is_cpu()&&states.device().is_cpu()&&",
    "g.device().is_cpu()&&beta.device().is_cpu()&&A_log.device().is_cpu()&&\n"
    "              dt_bias.device().is_cpu()&&states.device().is_cpu()&&")
old_check = """  TORCH_CHECK(g.sizes()==q.sizes()&&g.scalar_type()==at::kFloat&&g.is_contiguous()&&
              beta.scalar_type()==at::kFloat&&beta.dim()==2&&beta.size(0)==T&&beta.size(1)==H&&
              beta.is_contiguous(),"g/beta FP32 contiguous");"""
replace_once(old_check, "  GateInput gate(g,beta,A_log,dt_bias,T,H,lower_bound);")
old_ptr = """  const BF* vp=v.data_ptr<BF>();const float* gp=g.data_ptr<float>();
  const float* bet=beta.data_ptr<float>();float* sp=states.data_ptr<float>();"""
replace_once(old_ptr, "  const BF* vp=v.data_ptr<BF>();float* sp=states.data_ptr<float>();")
assert candidate.count("qp,kp,gp,bet") == 3
candidate = candidate.replace("qp,kp,gp,bet", "qp,kp,gate")
assert candidate.count("vp,bet,start") == 3
candidate = candidate.replace("vp,bet,start", "vp,start")
old_call = "execute(q,k,v,g,beta,states,indices,cu,"
new_call = "execute(q,k,v,g,beta,A_log,dt_bias,lower_bound,states,indices,cu,"
assert candidate.count(old_call) == 2
candidate = candidate.replace(old_call, new_call)
old_schema = "Tensor g, Tensor beta, Tensor(a!) states"
new_schema = ("Tensor raw_gate, Tensor raw_beta, Tensor A_log, Tensor dt_bias, "
              "float lower_bound, Tensor(a!) states")
assert candidate.count(old_schema) == 2
candidate = candidate.replace(old_schema, new_schema)
assert "gp,bet" not in candidate and "vp,bet" not in candidate
probe_marker = "} // namespace kda_cache_fused_gate\nTORCH_LIBRARY("
assert candidate.count(probe_marker) == 1
candidate = candidate.replace(probe_marker,
    (HERE / "probe.inc").read_text() + "\n" + probe_marker)
candidate = candidate.replace(
    "TORCH_LIBRARY(kda_cache_fused_gate,m) {",
    'TORCH_LIBRARY(kda_cache_fused_gate,m) {\n'
    '  m.def("probe(Tensor q, Tensor k, Tensor raw_gate, Tensor raw_beta, '
    'Tensor A_log, Tensor dt_bias, float lower_bound) -> (Tensor, Tensor)");')
candidate = candidate.replace(
    "TORCH_LIBRARY_IMPL(kda_cache_fused_gate,CPU,m) {",
    'TORCH_LIBRARY_IMPL(kda_cache_fused_gate,CPU,m) {\n'
    '  m.impl("probe",kda_cache_fused_gate::probe);')
name = "kda_cache_fused_gate_20261201"
build = ROOT / ".cache/torch_extensions" / name
build.mkdir(parents=True, exist_ok=True)
generated = build / (name + ".cpp")
generated.write_text(prefix + "\n" + candidate)
(build / "cache_helpers.inc").write_text(HELPER.read_text())
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-std=c++20", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(name=name, sources=[str(generated)], build_directory=str(build),
              extra_include_paths=[str(build)], extra_cflags=flags,
              extra_ldflags=["-fopenmp"], is_python_module=False, verbose=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt = {
    "source_sha256": sha(SOURCE), "helper_sha256": sha(HELPER),
    "team_candidate_sha256": sha(TEAM),
    "fused_prepare_sha256": sha(HERE / "fused_prepare.inc"),
    "generated_sha256": sha(generated), "binary_sha256": sha(binary),
    "flags": flags,
}
(build / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("FUSED_GATE_BUILD_COMPLETE", json.dumps(receipt), flush=True)
