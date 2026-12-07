"""Build an isolated full KDA operator with the cooperative prefill core."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp"
BUILD = ROOT / ".cache/torch_extensions/kda_graph_sync_profile_20261201"
BUILD.mkdir(parents=True, exist_ok=True)
text = SOURCE.read_text()
old_check = 'TORCH_CHECK(variant==0 || variant==1,"variant must be baseline=0 or AMX=1");'
new_check = 'TORCH_CHECK(variant>=0 && variant<=3,"variant must be GPU=0, AMX=1 or cooperative=2");'
assert text.count(old_check) == 1
text = text.replace(old_check, new_check)
old_forward_check = 'TORCH_CHECK(core_variant==0 || core_variant==1,"core_variant must be 0 or 1");'
new_forward_check = 'TORCH_CHECK(core_variant>=0 && core_variant<=3,"core_variant must be 0, 1 or 2");'
assert text.count(old_forward_check) == 1
text = text.replace(old_forward_check, new_forward_check)
old_arm = """  } else {
    name=(!is_decode && use_balanced_core(idx,cu,q.size(1)))?
      "kda_cache_vecnorm::balanced":"kda_cache_vecnorm::reference";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(is_decode?2:7),int64_t(447)};
  }
"""
new_arm = """  } else if(variant==1 || is_decode || q.size(0)<=16) {
    name=(!is_decode && use_balanced_core(idx,cu,q.size(1)))?
      "kda_cache_vecnorm::balanced":"kda_cache_vecnorm::reference";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(is_decode?2:7),int64_t(447)};
  } else if(variant==2) {
    // Shared preparation across two value workers.
    name="kda_cache_team::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(2),int64_t(8),int64_t(0),
          int64_t(0),int64_t(0),true};
  } else {
    // Value-only parallelism: both workers repeat preparation locally.
    name="kda_cache_team::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(2),int64_t(1),int64_t(0),
          int64_t(1),int64_t(0),true};
  }
"""
assert text.count(old_arm) == 1
text = text.replace(old_arm, new_arm)
assert text.count("kda_graph_ab_v2") >= 4
text = text.replace("kda_graph_ab_v2", "kda_graph_sync_profile")
# Keep the numerical kernel identical; request its observer-only worker metrics.
assert text.count('name="kda_cache_team::prefill";') == 2
text = text.replace('name="kda_cache_team::prefill";',
                    'name="kda_cache_team::profile_prefill";')
old_cache = "std::unordered_map<const void*, PackedEntry> weight_cache;"
assert text.count(old_cache) == 1
text = text.replace(old_cache, old_cache + "\nthread_local at::Tensor last_worker_metrics;")
old_check = """  const bool has_phases=variant==0 && !is_decode;
  TORCH_CHECK(args.size()==(has_phases?3:2) &&
              args[0].isTensor() && args[1].isTensor(),
              "KDA core return contract");
  return {args[0].toTensor(),args[1].toTensor()};"""
new_check = """  const bool has_phases=variant==0 && !is_decode;
  const bool has_workers=variant>=2 && !is_decode && q.size(0)>16;
  TORCH_CHECK(args.size()==((has_phases||has_workers)?3:2) &&
              args[0].isTensor() && args[1].isTensor(),
              "KDA core return contract");
  last_worker_metrics=has_workers?args[2].toTensor():at::Tensor();
  return {args[0].toTensor(),args[1].toTensor()};"""
assert text.count(old_check) == 1
text = text.replace(old_check, new_check)
end = "\n}\nTORCH_LIBRARY(kda_graph_sync_profile,m) {"
assert text.count(end) == 1
text = text.replace(end, """
at::Tensor take_worker_metrics(const at::Tensor& anchor) {
  (void)anchor;
  at::Tensor result=last_worker_metrics;
  last_worker_metrics=at::Tensor();
  return result;
}
}
TORCH_LIBRARY(kda_graph_sync_profile,m) {""")
schema = ' m.def("reserve_forward_workspace(Tensor anchor, int tokens, int heads) -> int");'
assert text.count(schema) == 1
text = text.replace(schema, schema + '\n m.def("take_worker_metrics(Tensor anchor) -> Tensor");')
implementation = ' m.impl("reserve_forward_workspace",kda_graph_sync_profile::reserve_forward_workspace);'
assert text.count(implementation) == 1
text = text.replace(implementation, implementation +
                    '\n m.impl("take_worker_metrics",kda_graph_sync_profile::take_worker_metrics);')
generated = BUILD / "kda_graph_sync_profile_20261201.cpp"
generated.write_text(text)
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(
    name="kda_graph_sync_profile_20261201",
    sources=[str(generated)], build_directory=str(BUILD),
    extra_cflags=flags, extra_ldflags=["-fopenmp"],
    is_python_module=False, verbose=True,
)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
dependencies = {
    "gpu_port_v7": ROOT / ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
    "amx_original": ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
    "team_serving_binary": ROOT / ".cache/torch_extensions/kda_cache_team_only_e2e_20261201/kda_cache_team_only_e2e_20261201.so",
    "short_conv": ROOT / ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
}
receipt = {
    "test_only": True,
    "source_sha256": sha(SOURCE),
    "generated_sha256": sha(generated),
    "binary_sha256": sha(binary),
    "dependencies": {k: sha(v) for k, v in dependencies.items()},
    "flags": flags,
}
(BUILD / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("COOP_E2E_GRAPH_BUILD_COMPLETE", json.dumps(receipt), flush=True)
