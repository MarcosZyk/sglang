"""Build an isolated full KDA operator with the cooperative prefill core."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp"
BUILD = ROOT / ".cache/torch_extensions/kda_graph_w16_ab_20261201"
BUILD.mkdir(parents=True, exist_ok=True)
text = SOURCE.read_text()
old_check = 'TORCH_CHECK(variant==0 || variant==1,"variant must be baseline=0 or AMX=1");'
new_check = 'TORCH_CHECK(variant>=0 && variant<=4,"variant must be GPU=0, AMX=1 or cooperative=2");'
assert text.count(old_check) == 1
text = text.replace(old_check, new_check)
old_forward_check = 'TORCH_CHECK(core_variant==0 || core_variant==1,"core_variant must be 0 or 1");'
new_forward_check = 'TORCH_CHECK(core_variant>=0 && core_variant<=4,"core_variant must be 0, 1 or 2");'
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
  } else if(variant==3) {
    // Value-only parallelism: both workers repeat preparation locally.
    name="kda_cache_team::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(2),int64_t(1),int64_t(0),
          int64_t(1),int64_t(0),true};
  } else {
    // Shared preparation with half as many windows as W8.
    name="kda_cache_team::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(2),int64_t(16),int64_t(0),
          int64_t(0),int64_t(0),true};
  }
"""
assert text.count(old_arm) == 1
text = text.replace(old_arm, new_arm)
assert text.count("kda_graph_ab_v2") >= 4
text = text.replace("kda_graph_ab_v2", "kda_graph_w16_ab")
generated = BUILD / "kda_graph_w16_ab_20261201.cpp"
generated.write_text(text)
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(
    name="kda_graph_w16_ab_20261201",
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
