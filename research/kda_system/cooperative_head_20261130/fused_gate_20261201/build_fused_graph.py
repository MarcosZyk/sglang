"""Build an isolated full KDA operator adding the fused-gate prefill arm."""
from pathlib import Path
import hashlib
import json
import os

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
SOURCE = ROOT / ".cache/torch_extensions/kda_graph_coop_e2e_20261201/kda_graph_coop_e2e_20261201.cpp"
PARENT_RECEIPT = ROOT / ".cache/torch_extensions/kda_graph_coop_e2e_20261201/receipt.json"
assert SOURCE.exists() and PARENT_RECEIPT.exists()
parent = json.loads(PARENT_RECEIPT.read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(SOURCE) == parent["generated_sha256"], "cooperative graph source changed"
text = SOURCE.read_text()
old_check = 'TORCH_CHECK(core_variant>=0 && core_variant<=2,"core_variant must be 0, 1 or 2");'
new_check = 'TORCH_CHECK(core_variant>=0 && core_variant<=3,"core_variant must be 0..3");'
assert text.count(old_check) == 1
text = text.replace(old_check,new_check)
old = """  auto operands=gate_stage(raw_gate,raw_beta,A_log,dt_bias,boundaries,T,H,
                           lower_bound,is_decode,core_variant==0);
  const double gated=profiling?now_ms():0;
  auto q=qkv.narrow(1,0,H*D).view({T,H,D});
  auto k=qkv.narrow(1,H*D,H*D).view({T,H,D});
  auto v=qkv.narrow(1,2*H*D,H*D).view({T,H,D});
  auto core=invoke_core(q,k,v,operands.first,operands.second,kda_state,idx,boundaries,
                        is_decode,!std::isnan(lower_bound),core_variant);
"""
new = """  auto q=qkv.narrow(1,0,H*D).view({T,H,D});
  auto k=qkv.narrow(1,H*D,H*D).view({T,H,D});
  auto v=qkv.narrow(1,2*H*D,H*D).view({T,H,D});
  CoreResult core;
  double gated=0;
  if(!is_decode && core_variant==3 && T>16) {
    gated=profiling?now_ms():0;
    std::vector<c10::IValue> args={
      q,k,v,raw_gate,raw_beta,A_log.reshape({H}),dt_bias,lower_bound,
      kda_state,idx,boundaries,int64_t(32),int64_t(2),int64_t(8),
      int64_t(0),int64_t(0),int64_t(0),true};
    auto op=c10::Dispatcher::singleton().findSchemaOrThrow(
      "kda_cache_fused_gate::prefill","");
    op.callBoxed(&args);
    TORCH_CHECK(args.size()==2&&args[0].isTensor()&&args[1].isTensor(),
                "fused KDA core return contract");
    core.output=args[0].toTensor();
    core.state=args[1].toTensor();
  } else {
    auto operands=gate_stage(raw_gate,raw_beta,A_log,dt_bias,boundaries,T,H,
                             lower_bound,is_decode,core_variant==0);
    gated=profiling?now_ms():0;
    core=invoke_core(q,k,v,operands.first,operands.second,kda_state,idx,boundaries,
                     is_decode,!std::isnan(lower_bound),
                     core_variant==3?1:core_variant);
  }
"""
assert text.count(old) == 1
text = text.replace(old,new)
assert text.count("kda_graph_coop_e2e") >= 4
text = text.replace("kda_graph_coop_e2e","kda_graph_fused_e2e")
NAME = "kda_graph_fused_e2e_20261201"
BUILD = ROOT / ".cache/torch_extensions" / NAME
BUILD.mkdir(parents=True,exist_ok=True)
generated = BUILD / (NAME+".cpp")
generated.write_text(text)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-std=c++20","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=NAME,sources=[str(generated)],build_directory=str(BUILD),
            extra_cflags=flags,extra_ldflags=["-fopenmp"],
            is_python_module=False,verbose=True)
dependencies={
    "parent_graph":SOURCE,
    "fused_core":ROOT / ".cache/torch_extensions/kda_cache_fused_gate_20261201/kda_cache_fused_gate_20261201.so",
}
receipt={
    "test_only":True,
    "parent_receipt":parent,
    "source_sha256":sha(Path(__file__)),
    "generated_sha256":sha(generated),
    "binary_sha256":sha(binary),
    "dependencies":{k:sha(v) for k,v in dependencies.items()},
    "flags":flags,
}
(BUILD/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("FUSED_GATE_FULL_GRAPH_BUILD_COMPLETE",json.dumps(receipt),flush=True)
