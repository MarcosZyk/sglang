"""Build an isolated prefill ablation graph and serving adapters. Docker only."""
from pathlib import Path
import hashlib,json,os,py_compile
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OLD=ROOT/"research/kda_system/intra_head_allocation_fix_20261202"
NS="kda_three_step";NAME=NS+"_20261202"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
SOURCE=ROOT/".cache/torch_extensions/kda_graph_head_reuse_20261202/kda_graph_head_reuse_20261202.cpp"
text=SOURCE.read_text().replace("kda_graph_head_reuse",NS)
begin=text.index("CoreResult invoke_core(");end=text.index("at::Tensor convolution_stage(",begin)
invoke="""CoreResult invoke_core(
    const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& gate_or_prefix,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,bool is_decode,bool safe_gate,
    int64_t variant) {
  TORCH_CHECK(variant>=0 && variant<=3,"valid three-step variant");
  const char* name;
  std::vector<c10::IValue> args;
  if(is_decode || (variant>0 && q.size(0)<=16)) {
    name="kda_cache_vecnorm::reference";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(32),
          int64_t(is_decode?2:7),int64_t(447)};
  } else if(variant==0) {
    name="kda_gpu_port_v7::core_prefill_prefix";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(64),true,safe_gate,false};
  } else {
    name="kda_head_reuse::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(32),
          int64_t(variant==3?2:1),int64_t(variant==1?1:8),int64_t(0),
          int64_t(variant==1?1:2),int64_t(0),true};
  }
  auto op=c10::Dispatcher::singleton().findSchemaOrThrow(name,"");
  op.callBoxed(&args);
  TORCH_CHECK(args.size()==(variant==0 && !is_decode?3:2),"KDA core return contract");
  return {args[0].toTensor(),args[1].toTensor()};
}
"""
text=text[:begin]+invoke+text[end:]
text=text.replace("core_variant<=8","core_variant<=3")
text=text.replace("lower_bound,is_decode,core_variant==0);","lower_bound,is_decode,core_variant==0 && !is_decode);")
build=ROOT/".cache/torch_extensions"/NAME;build.mkdir(parents=True,exist_ok=True)
generated=build/(NAME+".cpp");generated.write_text(text)
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
binary=load(name=NAME,sources=[str(generated)],build_directory=str(build),
 extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
receipt={"source_sha256":sha(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp"),
 "parent_graph_sha256":sha(SOURCE),"generated_sha256":sha(generated),"binary_sha256":sha(binary),
 "builder_sha256":sha(__file__),"flags":flags,
 "arms":{"G":"GPU-dataflow CPU port C64; frozen AMX decode","S1":"streaming C32 pv1 private W1",
         "S2":"streaming C32 pv1 private W8","S3":"streaming C32 pv2 private W8"},
 "reuse_receipt":json.loads((ROOT/".cache/torch_extensions/kda_head_reuse_20261202/receipt.json").read_text())}
(build/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
runtime=(OLD/"runtime_study_prep_measured.py").read_text()
first=runtime.index("VARIANTS = ");last=runtime.index("\nPHASES",first)
runtime=runtime[:first]+'VARIANTS = {"G":0,"S1":1,"S2":2,"S3":3}'+runtime[last:]
first=runtime.index('    observer = ');last=runtime.index('    base.variant = ',first)
runtime=runtime[:first]+'''    observer = False
    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so"))
    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_three_step_20261202/kda_three_step_20261202.so"))
    graph = torch.ops.kda_three_step
'''+runtime[last:]
runtime=runtime.replace("args[-2] not in (2,3,4,5,6,7,8)","args[-2] not in (0,1,2,3)")
(HERE/"runtime_study.py").write_text(runtime)
plugin=(OLD/"plugin/sitecustomize.py").read_text().replace("intra_head_allocation_fix_20261202","three_step_ablation_20261202").replace("runtime_study_prep","runtime_study")
(HERE/"plugin").mkdir(exist_ok=True);(HERE/"plugin/sitecustomize.py").write_text(plugin)
runner=(OLD/"run_serving.py").read_text()
first=runner.index('parser.add_argument("--variant"');last=runner.index('\nparser.add_argument("--rounds"',first)
runner=runner[:first]+'parser.add_argument("--variant", choices=("G","S1","S2","S3","paired"), default="paired")'+runner[last:]
first=runner.index("GRAPH_NAME = ");last=runner.index("\n\nassert args.seed",first)
runner=runner[:first]+'GRAPH_NAME = "kda_three_step_20261202"'+runner[last:]
first=runner.index("VARIANTS = ");last=runner.index("\nOUTPUT_TOKENS",first)
runner=runner[:first]+'VARIANTS = ("G","S1","S2","S3")'+runner[last:]
runner=runner.replace("intra_head_allocation_fix_20261202","three_step_ablation_20261202")
runner=runner.replace('HERE / "runtime_study_prep.py"','HERE / "runtime_study.py"')
runner=runner.replace('HERE / "cooperative_head_reuse.inc", HERE / "patch_and_build.py",','HERE / "build.py", HERE / "validate_replay.py",')
runner=runner.replace('"head_value_only" if args.variant=="paired" else args.variant','"S1" if args.variant=="paired" else args.variant')
first=runner.index('    pairs=((');last=runner.index('    if args.variant=="paired":',first)
runner=runner[:first]+'''    pairs=(("G","S1"),("S1","S2"),("S2","S3"),("G","S3"))
'''+runner[last:]
# Cross-algorithm ID parity is recorded; within S1/S2/S3 it is required.
runner=runner.replace('    assert status["output_parity"]','''    status["output_parity_by_variant"] = {
        v: all(r["output_ids"] == next(x["output_ids"] for x in status["rows"] if x["variant"]==v)
               for r in status["rows"] if r["variant"]==v) for v in VARIANTS}
    amx_outputs = [r["output_ids"] for r in status["rows"] if r["variant"]!="G"]
    status["amx_output_parity"] = all(x==amx_outputs[0] for x in amx_outputs)
    assert status["amx_output_parity"] and all(status["output_parity_by_variant"].values())''')
runner=runner.replace('    status["graph_receipt"]', '    status["graph_receipt"]')
runner=runner.replace('    "warmups": [],','    "fixed_decode": "kda_cache_vecnorm::reference C32 mode2 tune447",\n    "warmups": [],')
runner=runner.replace('        row["metrics"] = {','''        row["auxiliary_ms"] = {
            "prefill_gate_plus_core_ms": sum(x["operator_phase_ms"]["gate_beta"]+x["operator_phase_ms"]["recurrence"] for x in prefill),
            "prefill_graph_wall_ms": sum(x["operator_wall_ms"] for x in prefill),
        }
        row["metrics"] = {''')
(HERE/"run_serving.py").write_text(runner)
for p in (HERE/"run_serving.py",HERE/"runtime_study.py",HERE/"plugin/sitecustomize.py"):
    py_compile.compile(str(p),doraise=True)
print("THREE_STEP_BUILD_COMPLETE",receipt,flush=True)
