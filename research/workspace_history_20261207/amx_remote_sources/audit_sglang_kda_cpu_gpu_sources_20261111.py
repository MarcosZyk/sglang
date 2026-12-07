"""Read-only KDA source/provenance audit; creates derived records, runs no benchmark."""
from pathlib import Path
import ast, datetime, hashlib, importlib.metadata, json, subprocess
assert Path("/.dockerenv").exists(), "Run this project analysis in Docker"
R=Path("/workspace")
O=R/"reports/kda_system/sglang_cpu_gpu_source_audit_20261111"
if O.exists():
    raise RuntimeError("Preserve the existing audit; choose a new output version")
base=Path("/opt/.venv/lib/python3.12/site-packages/sglang")
checkout=Path("/sgl-workspace/sglang")
git=["git","-c","safe.directory="+str(checkout),"-C",str(checkout)]
def git_read(*args):
    p=subprocess.run(git+list(args),capture_output=True,check=True)
    return p.stdout
def digest(data):
    return hashlib.sha256(data).hexdigest()
commit=git_read("rev-parse","HEAD").decode().strip()
paths=[
"srt/layers/attention/linear/kernels/kda_triton.py",
"srt/layers/attention/linear/kda_backend.py",
"srt/layers/attention/linear/kernels/gdn_triton.py",
"kernels/ops/attention/fla/kda.py",
"kernels/ops/attention/fla/chunk_delta_h.py",
"kernels/ops/attention/fla/fused_recurrent.py",
]
records=[]
for rel in paths:
    installed=(base/rel).read_bytes()
    tracked=git_read("show","HEAD:python/sglang/"+rel)
    assert installed==tracked, "Installed/checkout mismatch: "+rel
    records.append(dict(path=rel,sha256=digest(installed),installed_matches_git=True,
                        git_url="https://github.com/sgl-project/sglang/blob/"+commit+"/python/sglang/"+rel))
metadata=[]
for d in importlib.metadata.distributions():
    name=d.metadata.get("Name","")
    if name in ("sglang-cpu","sglang-kernel-cpu"):
        metadata.append(dict(name=name,version=d.version,direct_url=json.loads(d.read_text("direct_url.json") or "{}")))
from sglang.srt.layers.attention.linear.kernels import kda_triton
stock=dict(module_file=kda_triton.__file__,
           decode_module=kda_triton.TritonKDAKernel.decode.__module__,
           chunk_kda_bound=hasattr(kda_triton,"chunk_kda"),
           recurrent_decode_bound=hasattr(kda_triton,"fused_sigmoid_gating_delta_rule_update"),
           supports_packed_decode=kda_triton.TritonKDAKernel.supports_packed_decode)
assert not stock["chunk_kda_bound"] and not stock["recurrent_decode_bound"]
gdn=(base/paths[2]).read_text()
assert "elif is_cpu():" in gdn and "chunk_gated_delta_rule_cpu" in gdn
source=R/"research/kda_system/kda_flow.cpp"
runtime=R/"reports/kda_system/flow_model_v10_20261110/plugin/kda_runtime.py"
cpu=source.read_text()
run_source=runtime.read_text()
assert "32,7,31" in run_source and "torch.ops.kda_flow.reference" in run_source
assert "adapter.execute=execute" in run_source
adapter=(R/"research/kda_system/sglang_adapter_optimality.py").read_text()
assert "kda_triton.chunk_kda=cpu_chunk_kda" in adapter
assert "kda_triton.TritonKDAKernel.decode=cpu_decode" in adapter
plan=json.loads((R/"reports/kda_system/flow_model_v10_20261110/plan.json").read_text())
hash_matches=[]
def find_source(obj):
    if isinstance(obj,dict):
        for key,value in obj.items():
            if str(key).endswith("kda_flow.cpp"):
                hash_matches.append(dict(key=key,recorded=value,current_sha256=digest(source.read_bytes())))
            find_source(value)
    elif isinstance(obj,list):
        for value in obj:find_source(value)
find_source(plan)
for row in hash_matches:
    if isinstance(row["recorded"],str) and len(row["recorded"])==64:
        assert row["recorded"]==row["current_sha256"],"Measured reference source changed"
O.mkdir(parents=True)
def excerpt(path,ranges):
    lines=path.read_text().splitlines()
    return "\n\n".join(str(path)+"\n"+"\n".join(str(i)+":"+lines[i-1] for i in range(lo,min(hi,len(lines))+1)) for lo,hi in ranges)+"\n"
(O/"CPU_REFERENCE_EXCERPTS.txt").write_text(excerpt(source,[(23,48),(140,180),(247,429)])+excerpt(runtime,[(86,124),(145,175),(191,213)]))
(O/"GPU_PREFILL_EXCERPTS.txt").write_text(excerpt(base/paths[3],[(1147,1271)])+excerpt(base/paths[4],[(397,438)]))
(O/"GPU_DECODE_EXCERPTS.txt").write_text(excerpt(base/paths[5],[(418,516),(638,715)]))
(O/"CPU_BINDING_EXCERPTS.txt").write_text(excerpt(base/paths[0],[(1,31),(130,164),(216,256)])+excerpt(base/paths[1],[(99,155),(194,265)])+excerpt(base/paths[2],[(1,38)]))
receipt=dict(complete=True,checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             scope="Installed SGLang source and our measured CPU adapter; no GPU/CPU timings",
             checkout_commit=commit,distributions=metadata,stock_cpu_module=stock,
             selected_sources=records,
             cpu_reference=dict(path=str(source.relative_to(R)),sha256=digest(source.read_bytes()),
                                measured_plan_source_entries=hash_matches,mode=7,tune=31,chunk=32,
                                runtime_path=str(runtime.relative_to(R)),runtime_sha256=digest(runtime.read_bytes()),
                                main_uses_project_cpu_adapter=True),
             imported_original_k3_step=dict(main_reference_selects=False,mode=6,
                                           explanation="Separate external CPU control; mode7 selects SIMD mode2 or AMX mode8"))
(O/"audit.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(dict(complete=True,directory=str(O),checkout_commit=commit,
                     installed_sources_matching_git=len(records),stock_cpu_bindings=stock,
                     measured_reference_hash_entries=len(hash_matches)),indent=2))
