"""Build a separate full prefill graph exposing the explored core policies."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=ROOT/"research/kda_system/core_scaling_20261204"
src=old/"frozen_inputs/research/kda_system/prefill_paper_20261203/generated/graph.cpp"
manifest=json.loads((old/"frozen_inputs/manifest.json").read_text())
rel="research/kda_system/prefill_paper_20261203/generated/graph.cpp"
assert sha(src)==manifest[rel]
s=src.read_text().replace("kda_paper_prefill","kda_budget_graph")
first=s.index("CoreResult invoke_core(");last=s.index("at::Tensor convolution_stage(",first)
core=r"""CoreResult invoke_core(
 const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
 const at::Tensor& gate,const at::Tensor& beta,const at::Tensor& state,
 const at::Tensor& idx,const at::Tensor& cu,bool decode,bool safe,int64_t variant) {
 TORCH_CHECK(!decode && variant>=0 && variant<=4,"isolated prefill policy0..4");
 const char* name=variant==0?"kda_head_reuse::prefill":
                         (variant==4?"kda_budget_team::forward":"kda_adaptive::forward");
 std::vector<c10::IValue> args;
 if(variant==0)args={q,k,v,gate,beta,state,idx,cu,int64_t(32),int64_t(2),int64_t(8),int64_t(0),int64_t(2),int64_t(0),true};
 else args={q,k,v,gate,beta,state,idx,cu,variant,int64_t(8),false};
 auto op=c10::Dispatcher::singleton().findSchemaOrThrow(name,"");op.callBoxed(&args);
 TORCH_CHECK(args.size()==(variant==0?2:3),"core return contract");
 return {args[0].toTensor(),args[1].toTensor()};
}
"""
s=s[:first]+core+s[last:]
assert s.count("core_variant==0 && !is_decode")==1
s=s.replace("core_variant==0 && !is_decode","false")
s=s.replace('TORCH_CHECK(core_variant>=0 && core_variant<=4,"core_variant must be 0, 1 or 2");','TORCH_CHECK(!is_decode && core_variant>=0 && core_variant<=4,"isolated prefill only");')
generated=HERE/"generated_graph";generated.mkdir(exist_ok=True);cpp=generated/"graph.cpp";cpp.write_text(s)
from torch.utils.cpp_extension import load
os.environ["MAX_JOBS"]="1"
build=ROOT/".cache/torch_extensions/kda_budget_graph_20261204";build.mkdir(parents=True,exist_ok=True)
flags=["-O3","-std=c++20","-march=native","-fvisibility=hidden"]
binary=load(name="kda_budget_graph_20261204",sources=[str(cpp)],build_directory=str(build),extra_cflags=flags,is_python_module=False,verbose=False)
baseline=ROOT/".cache/torch_extensions/kda_paper_prefill_20261203/kda_paper_prefill_20261203.so"
assert sha(baseline)==manifest[str(baseline.relative_to(ROOT))]
receipt={"complete":True,"original_graph_source_sha256":sha(src),"original_graph_binary_sha256":sha(baseline),"binary":str(binary),"binary_sha256":sha(binary),"source_sha256":sha(cpp),"builder_sha256":sha(__file__),"namespace":"kda_budget_graph","flags":flags}
(build/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
(generated/"build_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("BUDGET_GRAPH_BUILD_COMPLETE",json.dumps(receipt),flush=True)
