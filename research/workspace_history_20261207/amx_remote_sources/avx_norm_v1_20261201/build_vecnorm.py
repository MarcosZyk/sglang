"""Build isolated AVX-512 norm reduction variants from the frozen AMX core."""
import argparse
import hashlib
import json
import os
from pathlib import Path

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
FROZEN = ROOT / "research/kda_system/cache_tuning_20261111"
parser = argparse.ArgumentParser()
parser.add_argument("--profile", action="store_true")
args = parser.parse_args()
name = "kda_cache_vecnorm_profile" if args.profile else "kda_cache_vecnorm"
build = ROOT / ".cache/torch_extensions" / (name + "_20261201")
build.mkdir(parents=True, exist_ok=True)
source = FROZEN / "kda_cache.cpp"
helper = FROZEN / "cache_helpers.inc"

AVX_NORM = r"""
inline void norm_row(float* qn,float* kn,float* eg,const BF* q,const BF* k,const float* g){
 __m512 qsum=_mm512_setzero_ps(),ksum=_mm512_setzero_ps();
 for(int d=0;d<D;d+=16){
  __m256i qb=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(q+d));
  __m256i kb=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(k+d));
  __m512 qv=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(qb),16));
  __m512 kv=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(kb),16));
  _mm512_storeu_ps(qn+d,qv);_mm512_storeu_ps(kn+d,kv);
  qsum=_mm512_add_ps(qsum,_mm512_mul_ps(qv,qv));
  ksum=_mm512_add_ps(ksum,_mm512_mul_ps(kv,kv));
 }
 float qs=1e-6f+_mm512_reduce_add_ps(qsum);
 float ks=1e-6f+_mm512_reduce_add_ps(ksum);
 float qscale=1.f/std::sqrt(qs*float(D)),kscale=1.f/std::sqrt(ks);
 __m512 qmul=_mm512_set1_ps(qscale),kmul=_mm512_set1_ps(kscale);
 for(int d=0;d<D;d+=16){
  _mm512_storeu_ps(qn+d,_mm512_mul_ps(_mm512_loadu_ps(qn+d),qmul));
  _mm512_storeu_ps(kn+d,_mm512_mul_ps(_mm512_loadu_ps(kn+d),kmul));
  at::vec::Vectorized<float>::loadu(g+d).exp().store(eg+d);
 }
}
"""
original = source.read_text()
start = original.index("inline void norm_row(")
end = original.index("inline void pack_b(", start)
assert original[start:end].count("for(int d=0;d<D;++d)") == 1
generated = (original[:start] + AVX_NORM + original[end:]).replace(
    "norm_row", "norm_row_vecnorm"
).replace("kda_cache", name)
generated_helper = helper.read_text().replace("kda_cache", name)
generated_source = build / (name + ".cpp")
generated_include = build / "cache_helpers.inc"
generated_source.write_text(generated)
generated_include.write_text(generated_helper)

os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-std=c++20", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]
if args.profile:
    flags.append("-DKC_PROFILE")
binary = load(
    name=name,
    sources=[str(generated_source)],
    build_directory=str(build),
    extra_include_paths=[str(build)],
    extra_cflags=flags,
    extra_ldflags=["-fopenmp"],
    is_python_module=False,
    verbose=True,
)
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt = dict(
    source_sha256=sha(source), helper_sha256=sha(helper),
    generated_source_sha256=sha(generated_source),
    generated_helper_sha256=sha(generated_include),
    binary_sha256=sha(binary), flags=flags,
)
(build / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print("VECNORM_BUILD_COMPLETE", name, json.dumps(receipt), flush=True)
