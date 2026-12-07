"""Read-only code audit snapshots. Run in Docker; no GPU kernels imported/executed."""
from pathlib import Path
import datetime,hashlib,importlib.metadata,importlib.util,json
assert Path("/.dockerenv").exists()
OUT=Path("/workspace/reports/kda_system/pipeline_origin_audit_20261202");OUT.mkdir(parents=True,exist_ok=True)
root=Path(importlib.util.find_spec("sglang").origin).parent
items={
 "gpu_runtime/kda.py":root/"kernels/ops/attention/fla/kda.py",
 "gpu_runtime/chunk_intra.py":root/"kernels/ops/attention/fla/chunk_intra.py",
 "gpu_runtime/chunk_delta_h.py":root/"kernels/ops/attention/fla/chunk_delta_h.py",
 "gpu_runtime/kda_triton.py":root/"srt/layers/attention/linear/kernels/kda_triton.py",
 "cpu/selected_runtime.py":Path("/workspace/research/kda_system/cache_tuning_20261111/selected_runtime.py"),
 "cpu/kda_graph_ab_v2.cpp":Path("/workspace/research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp"),
 "cpu/kda_cache.cpp":Path("/workspace/research/kda_system/cache_tuning_20261111/kda_cache.cpp"),
 "cpu/cooperative_head.inc":Path("/workspace/research/kda_system/cooperative_head_20261130/cooperative_head.inc"),
 "cpu/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md":Path("/workspace/research/kda_system/cache_tuning_20261111/INTRA_HEAD_PARALLEL_PROPOSAL_CN.md"),
 "cpu/experimental_graph_builder.py":Path("/workspace/research/kda_system/cooperative_head_20261130/e2e/build_graph.py")}
try: version=importlib.metadata.version("sglang")
except importlib.metadata.PackageNotFoundError: version="N/A: runtime source snapshot has no distribution metadata"
receipt={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
 "scope":"source inspection only; no GPU execution or performance measurements",
 "image_id":"sha256:803a155b27835721da96406a79bd12be027adb72eefacf7e2262a21239504503",
 "sglang_installed_version":version,"files":{}}
for label,source in items.items():
 dest=OUT/label;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(source.read_bytes())
 lines=source.read_text().splitlines()
 anchors=[]
 needles=["def chunk_kda_fwd(","chunk_size = 64","w, u, _, kg, Aqk","h, v_new =","o = chunk_gla","for i_t in range(NT)","b_h1 = tl.zeros","b_h1 += tl.load(p_h0","tl.store(p_h1","h = k.new_empty","def chunk_kda_fwd_intra(","grid = (NT","op=torch.ops.kda_cache","return op(","for(int start=cp[n]","kda_cache_prefill::window_prefill","name=(!is_decode","name=\"kda_cache_team::prefill\"","prep_mode==1","prep_mode==2","for(int64_t first=0","**统一抽象**","**Baseline**"]
 for i,line in enumerate(lines,1):
  if any(n in line for n in needles):anchors.append({"line":i,"text":line})
 receipt["files"][label]={"source":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),"anchors":anchors}
(OUT/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("PIPELINE_ORIGIN_AUDIT",json.dumps(receipt),flush=True)
