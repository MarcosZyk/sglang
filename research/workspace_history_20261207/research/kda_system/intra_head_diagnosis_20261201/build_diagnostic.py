"""Build isolated batching and thread CPU-time controls; run only in Docker."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
BASE = ROOT / ".cache/torch_extensions/kda_cache_vecnorm_20261201"
CANDIDATE = ROOT / "research/kda_system/cooperative_head_20261130/cooperative_head.inc"
NAME = "kda_head_diagnostic_20261201"
BUILD = ROOT / ".cache/torch_extensions" / NAME
BUILD.mkdir(parents=True, exist_ok=True)
source = (BASE / "kda_cache_vecnorm.cpp").read_text()
marker = "TORCH_LIBRARY(kda_cache_vecnorm,m){"
assert source.count(marker) == 1
prefix = source.split(marker)[0]
candidate = CANDIDATE.read_text()


def replace(old, new):
    global candidate
    assert candidate.count(old) == 1, old
    candidate = candidate.replace(old, new)


replace("#include <numeric>", """#include <numeric>
#include <time.h>
inline double diagnostic_cpu_stamp() {
  timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID,&ts);
  return double(ts.tv_sec)*1e9+double(ts.tv_nsec);
}""")
candidate = candidate.replace("kda_cache_team", "kda_head_diagnostic")
replace('at::zeros({P,9}', 'at::zeros({P,16}')
replace("""    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;""",
"""    Prepared* private_window=scratch.private_prepared.data();
    double prep_ns=0,consume_ns=0,wait_ns=0;
    double prep_cpu_ns=0,consume_cpu_ns=0,wait_cpu_ns=0;
    int64_t prep_calls=0,consume_calls=0;
    const double cpu_start=profile?diagnostic_cpu_stamp():0;
    const double loop_start=profile?kda_cache_vecnorm_prefill::flow_stamp():0;""")

# Phase CPU clocks belong only to the observer entrypoint.
candidate = candidate.replace(
    "const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;",
    "const double t0=profile?kda_cache_vecnorm_prefill::flow_stamp():0;\n"
    "              const double c0=profile?diagnostic_cpu_stamp():0;")
candidate = candidate.replace(
    "if(profile)prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;",
    "if(profile) { prep_cpu_ns+=diagnostic_cpu_stamp()-c0;"
    " prep_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0; ++prep_calls; }")
candidate = candidate.replace(
    "const double t1=profile?kda_cache_vecnorm_prefill::flow_stamp():0;",
    "const double t1=profile?kda_cache_vecnorm_prefill::flow_stamp():0;\n"
    "            const double c1=profile?diagnostic_cpu_stamp():0;")
candidate = candidate.replace(
    "if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t1;",
    "if(profile) { consume_cpu_ns+=diagnostic_cpu_stamp()-c1;"
    " consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t1; ++consume_calls; }")
candidate = candidate.replace(
    "if(profile)consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0;",
    "if(profile) { consume_cpu_ns+=diagnostic_cpu_stamp()-c0;"
    " consume_ns+=kda_cache_vecnorm_prefill::flow_stamp()-t0; ++consume_calls; }")
candidate = candidate.replace(
    "barriers[team].wait(int(pv),profile?&wait_ns:nullptr);",
    "{ const double cb=profile?diagnostic_cpu_stamp():0;"
    " barriers[team].wait(int(pv),profile?&wait_ns:nullptr);"
    " if(profile)wait_cpu_ns+=diagnostic_cpu_stamp()-cb; }")

replace("double* row=metrics.data_ptr<double>()+tid*9;",
        "double* row=metrics.data_ptr<double>()+tid*16;")
replace("row[8]=CPU_COUNT(&affinity);",
"""row[8]=CPU_COUNT(&affinity);
      row[9]=(diagnostic_cpu_stamp()-cpu_start)*1e-6;
      row[10]=prep_cpu_ns*1e-6;
      row[11]=consume_cpu_ns*1e-6;
      row[12]=wait_cpu_ns*1e-6;
      row[13]=prep_calls;row[14]=consume_calls;
      row[15]=sizeof(Prepared);""")
generated = BUILD / (NAME + ".cpp")
generated.write_text(prefix + "\n" + candidate)
(BUILD / "cache_helpers.inc").write_text((BASE / "cache_helpers.inc").read_text())
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-std=c++20", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
binary = load(name=NAME, sources=[str(generated)], build_directory=str(BUILD),
              extra_include_paths=[str(BUILD)], extra_cflags=flags,
              extra_ldflags=["-fopenmp"], is_python_module=False, verbose=True)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
receipt = {
    "test_only": True, "base_sha256": sha(BASE / "kda_cache_vecnorm.cpp"),
    "candidate_sha256": sha(CANDIDATE), "generated_sha256": sha(generated),
    "builder_sha256": sha(__file__), "binary_sha256": sha(binary),
    "helper_sha256": sha(BUILD / "cache_helpers.inc"), "flags": flags,
    "changes": ["isolated namespace", "persistent worker/caller scratch and private window mode=2",
                "observer-only phase thread CPU clocks and call counts"],
}
(BUILD / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("DIAGNOSTIC_BUILD_COMPLETE", json.dumps(receipt), flush=True)
