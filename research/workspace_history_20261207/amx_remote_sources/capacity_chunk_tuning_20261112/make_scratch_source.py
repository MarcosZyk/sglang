"""Ordinary allocation-lifetime control, preserving the exact GPU computation."""
from capacity_common import *
import difflib
old=(S/"kda_gpu_capacity.cpp").read_text()
assert sha(S/"kda_gpu_capacity.cpp")=="cafd571e2682dcfc2bce8bc96afedf46b8be5de54dbd9a897ff3ccee10a8399b"
needle="  std::vector<float> L(C*ld),M(C*ld);"
assert old.count(needle)==1
new=old.replace(needle,"  // Ordinary scratch lifetime only: same sizes, zeroing, pointers/strides and math.\n  thread_local std::vector<float> L,M;\n  L.resize(int64_t(C)*ld);M.resize(int64_t(C)*ld);")
new=new.replace("kda_gpu_capacity","kda_gpu_capacity_scratch")
target=S/"kda_gpu_capacity_scratch.cpp";assert not target.exists();target.write_text(new)
patch=O/"SCRATCH_LIFETIME_ONLY_DIFF.patch";assert not patch.exists()
patch.write_text("".join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile="kda_gpu_capacity.cpp",tofile="kda_gpu_capacity_scratch.cpp")))
write(O/"SCRATCH_DERIVATION.json",{"complete":True,"utc":utc(),"parent_sha256":sha(S/"kda_gpu_capacity.cpp"),"source_sha256":sha(target),"patch_sha256":sha(patch),
      "changes":"Namespace plus retain the same inverse L/M scratch allocation per worker across calls. Full zeroing per chunk, algorithm, precision, generic packing, stages, and sizes/strides unchanged. Diagnostic support control; no KDA architectural redesign."})
print("SCRATCH SOURCE",sha(target),flush=True)
