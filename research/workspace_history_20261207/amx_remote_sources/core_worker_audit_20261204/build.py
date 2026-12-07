"""Prepare exact operands with frozen graph stages, and inspect BRGEMM JIT ISA. Docker only."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OLD=ROOT/"research/kda_system/core_scaling_20261204"
BUILD=ROOT/".cache/experiment_build/core_worker_audit_20261204";BUILD.mkdir(parents=True,exist_ok=True)
os.environ["MAX_JOBS"]="1"
import torch
from torch.utils.cpp_extension import load
source=OLD/"frozen_inputs/research/kda_system/prefill_paper_20261203/generated/graph.cpp"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((OLD/"frozen_inputs/manifest.json").read_text())
assert sha(source)==manifest["research/kda_system/prefill_paper_20261203/generated/graph.cpp"]
prefix=source.read_text().split("std::tuple<at::Tensor,c10::optional<at::Tensor>> forward(",1)[0]
prefix=prefix.replace("namespace kda_paper_prefill {","namespace kda_worker_inputs {")
cpp=BUILD/"inputs.cpp";cpp.write_text(prefix+(HERE/"inputs_tail.inc").read_text())
load(name="kda_worker_inputs_20261204",sources=[str(cpp)],build_directory=str(BUILD),extra_cflags=["-O2","-fopenmp"],extra_ldflags=["-fopenmp"],is_python_module=False,verbose=False)
load(name="kda_worker_brgemm_20261204",sources=[str(HERE/"brgemm_probe.cpp")],build_directory=str(BUILD),extra_cflags=["-O2","-fopenmp"],extra_ldflags=["-fopenmp"],is_python_module=False,verbose=False)
receipt={"complete":True,"source_graph_sha256":sha(source),"sources":{p.name:sha(p) for p in (cpp,HERE/"inputs_tail.inc",HERE/"brgemm_probe.cpp",HERE/"build.py")},"binaries":{p.name:sha(p) for p in BUILD.glob("*.so")}}
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("WORKER_AUDIT_BUILD_COMPLETE",json.dumps(receipt),flush=True)
