"""Generate serving graphs and matched-pair runners. Docker only."""
from pathlib import Path
import hashlib,json,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
OLD=ROOT/"research/kda_system/intra_head_diagnosis_20261201"
ORIGINAL=ROOT/".cache/torch_extensions/kda_graph_head_diag_20261201/kda_graph_head_diag_20261201.cpp"
BASE=ROOT/"research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp"
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
os.environ["MAX_JOBS"]="4"
from torch.utils.cpp_extension import load
for observer in (False,True):
    ns="kda_graph_head_reuse_profile" if observer else "kda_graph_head_reuse"
    name=ns+"_20261202"
    build=ROOT/".cache/torch_extensions"/name
    build.mkdir(parents=True,exist_ok=True)
    text=ORIGINAL.read_text().replace("kda_graph_head_diag",ns)
    begin=text.index("CoreResult invoke_core(")
    end=text.index("at::Tensor convolution_stage(",begin)
    invoke="""CoreResult invoke_core(
    const at::Tensor& q,const at::Tensor& k,const at::Tensor& v,
    const at::Tensor& gate_or_prefix,const at::Tensor& beta,const at::Tensor& state,
    const at::Tensor& idx,const at::Tensor& cu,bool is_decode,bool safe_gate,
    int64_t variant) {
  TORCH_CHECK(variant>=0 && variant<=8,"valid allocation study variant");
  const char* name;
  std::vector<c10::IValue> args;
  if(variant==0) {
    name=is_decode?"kda_gpu_port_v7::core":"kda_gpu_port_v7::core_prefill_prefix";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(64),true,is_decode?false:safe_gate};
    if(!is_decode)args.emplace_back(false);
  } else if(variant==1 || is_decode || q.size(0)<=16) {
    name=(!is_decode && use_balanced_core(idx,cu,q.size(1)))?
      "kda_cache_vecnorm::balanced":"kda_cache_vecnorm::reference";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(is_decode?2:7),int64_t(447)};
  } else {
    const bool legacy=variant>=5 && variant<=7;
    const int kind=legacy?int(variant)-3:int(variant);
    name=legacy?"kda_head_diagnostic::prefill":"kda_head_reuse::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,int64_t(32),
          int64_t(kind==8?1:2),int64_t(kind==2||kind==4?8:1),int64_t(0),
          int64_t(kind==2?0:(kind==4?2:1)),int64_t(0),true};
  }
  auto op=c10::Dispatcher::singleton().findSchemaOrThrow(name,"");
  op.callBoxed(&args);
  const bool has_phases=variant==0 && !is_decode;
  TORCH_CHECK(args.size()==(has_phases?3:2) && args[0].isTensor() && args[1].isTensor(),
              "KDA core return contract");
  return {args[0].toTensor(),args[1].toTensor()};
}
"""
    if observer:
        invoke=invoke.replace("kda_head_diagnostic::prefill","kda_head_diagnostic::profile_prefill")
        invoke=invoke.replace("kda_head_reuse::prefill","kda_head_reuse::profile_prefill")
        invoke=invoke.replace('  TORCH_CHECK(args.size()==(has_phases?3:2)',
            '  const bool has_workers=variant>=2 && !is_decode && q.size(0)>16;\n'
            '  TORCH_CHECK(args.size()==((has_phases||has_workers)?3:2)')
        invoke=invoke.replace("  return {args[0].toTensor(),args[1].toTensor()};",
            "  last_worker_metrics=has_workers?args[2].toTensor():at::Tensor();\n"
            "  return {args[0].toTensor(),args[1].toTensor()};")
        text=text.replace("std::unordered_map<const void*, PackedEntry> weight_cache;",
            "std::unordered_map<const void*, PackedEntry> weight_cache;\nthread_local at::Tensor last_worker_metrics;")
    text=text[:begin]+invoke+text[end:] if not observer else text
    if observer:
        # Declaration inserted above the replacement changes string offsets.
        begin=text.index("CoreResult invoke_core(")
        end=text.index("at::Tensor convolution_stage(",begin)
        text=text[:begin]+invoke+text[end:]
        token="\n}\nTORCH_LIBRARY("+ns+",m) {"
        assert text.count(token)==1
        text=text.replace(token,"""
at::Tensor take_worker_metrics(const at::Tensor& anchor) {
 (void)anchor;auto r=last_worker_metrics;last_worker_metrics=at::Tensor();return r;
}
}
TORCH_LIBRARY("""+ns+""",m) {""")
        text=text.replace(' m.def("reserve_forward_workspace(Tensor anchor, int tokens, int heads) -> int");',
            ' m.def("reserve_forward_workspace(Tensor anchor, int tokens, int heads) -> int");\n'
            ' m.def("take_worker_metrics(Tensor anchor) -> Tensor");')
        text=text.replace(' m.impl("reserve_forward_workspace",'+ns+'::reserve_forward_workspace);',
            ' m.impl("reserve_forward_workspace",'+ns+'::reserve_forward_workspace);\n'
            ' m.impl("take_worker_metrics",'+ns+'::take_worker_metrics);')
    text=text.replace("core_variant<=4","core_variant<=8")
    generated=build/(name+".cpp");generated.write_text(text)
    flags=["-O3","-march=native","-DCPU_CAPABILITY_AVX512","-fopenmp"]
    binary=load(name=name,sources=[str(generated)],build_directory=str(build),
       extra_cflags=flags,extra_ldflags=["-fopenmp"],is_python_module=False,verbose=True)
    receipt={"observer":observer,"source_sha256":sha(BASE),"original_graph_sha256":sha(ORIGINAL),
      "generated_sha256":sha(generated),"binary_sha256":sha(binary),"flags":flags,
      "reuse_receipt":json.loads((ROOT/".cache/torch_extensions/kda_head_reuse_20261202/receipt.json").read_text())}
    (build/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("REUSE_GRAPH_BUILT",name,flush=True)

variants=("head_value_only","head_private_window","head_team",
          "old_head_value_only","old_head_private_window","old_head_team","head_owner")
runner=(OLD/"run_prep_serving.py").read_text().replace('HERE / "run_prep_serving.py"', 'HERE / "run_serving.py"')
runner=runner.replace('"head_value_only", "head_team", "head_private_window"',repr(variants)[1:-1])
runner=runner.replace('required=True)\nparser.add_argument("--requests"',
    'default="paired")\nparser.add_argument("--rounds", type=int, default=4)\nparser.add_argument("--requests"')
# argparse choices must also accept paired.
runner=runner.replace("choices=("+repr(variants)[1:-1]+")","choices="+repr(variants+("paired",)))
runner=runner.replace("intra_head_diagnosis_20261201","intra_head_allocation_fix_20261202")
runner=runner.replace('("kda_graph_head_diag_profile"','("kda_graph_head_reuse_profile"')
runner=runner.replace('else "kda_graph_head_diag")+"_20261201"','else "kda_graph_head_reuse")+"_20261202"')
runner=runner.replace('set_variant(args.variant, "startup",','set_variant("head_value_only" if args.variant=="paired" else args.variant, "startup",')
first=runner.index("    # Each fresh server process executes exactly one recurrent implementation.")
last=runner.index("    trace = [json.loads(line)",first)
new="""    import random
    rng=random.Random(args.seed+12202)
    warm_variants=VARIANTS if args.variant=="paired" else (args.variant,)
    for variant in warm_variants:
        for rep in range(args.warmups):
            arm=f"warm_{variant}_{rep}"
            row=generate(8192,variant,"warmup",arm,False)
            status["warmups"].append(row)
            write_json(STATUS,status)
    status["pairs"]=[]
    pairs=(("head_owner","head_value_only"),
           ("head_value_only","head_private_window"),
           ("head_value_only","head_team"),
           ("old_head_value_only","head_value_only"),
           ("old_head_private_window","head_private_window"),
           ("old_head_team","head_team"))
    if args.variant=="paired":
        for rep in range(args.rounds):
            order=list(pairs);rng.shuffle(order)
            for base,candidate in order:
                arms=[]
                for role,variant in (("base0",base),("candidate",candidate),("base1",base)):
                    arm=f"r{rep}_{base}_to_{candidate}_{role}"
                    status["active"]={"case":"L8192","phase":"main","arm":arm,"variant":variant}
                    write_json(STATUS,status)
                    row=generate(8192,variant,"main",arm,False)
                    status["rows"].append(row);arms.append(arm)
                    write_json(STATUS,status)
                    print("PAIRED_MAIN",args.seed,rep,base,candidate,role,round(row["ttft_ms"],3),flush=True)
                status["pairs"].append({"round":rep,"baseline":base,"candidate":candidate,"arms":arms})
                write_json(STATUS,status)
    else:
        for rep in range(args.requests):
            arm=f"main_8192_{rep}"
            row=generate(8192,args.variant,"main",arm,False)
            status["rows"].append(row)
            write_json(STATUS,status)
            print("SINGLE_MAIN",args.variant,args.seed,rep,round(row["ttft_ms"],3),flush=True)

"""
runner=runner[:first]+new+runner[last:]
# Include the fixed source and exact builder in the status manifest.
runner=runner.replace('HERE / "plugin/sitecustomize.py",',
    'HERE / "plugin/sitecustomize.py", HERE / "cooperative_head_reuse.inc", HERE / "patch_and_build.py",')
(HERE/"run_serving.py").write_text(runner)
runtime=(OLD/"runtime_study_prep.py").read_text()
runtime=runtime.replace('VARIANTS = {"head_value_only": 3, "head_team": 2, "head_private_window": 4}',
 'VARIANTS = {"head_value_only":3,"head_team":2,"head_private_window":4,"old_head_value_only":6,"old_head_team":5,"old_head_private_window":7,"head_owner":8}')
runtime=runtime.replace('"kda_graph_head_diag_profile"','"kda_graph_head_reuse_profile"').replace('"kda_graph_head_diag"','"kda_graph_head_reuse"')
runtime=runtime.replace('(graph_name+"_20261201")','(graph_name+"_20261202")')
runtime=runtime.replace('graph_name+"_20261201.so"','graph_name+"_20261202.so"')
runtime=runtime.replace('args[-2] not in (2, 3, 4)','args[-2] not in (2,3,4,5,6,7,8)')
anchor='    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_head_diagnostic_20261201/kda_head_diagnostic_20261201.so"))'
assert runtime.count(anchor)==1
runtime=runtime.replace(anchor,anchor+'\n    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_head_reuse_20261202/kda_head_reuse_20261202.so"))')
(HERE/"runtime_study_prep.py").write_text(runtime)
plugin=(OLD/"plugin/sitecustomize.py").read_text().replace("intra_head_diagnosis_20261201","intra_head_allocation_fix_20261202")
(HERE/"plugin").mkdir(exist_ok=True)
(HERE/"plugin/sitecustomize.py").write_text(plugin)
# Compile-only syntax check does not start serving.
import py_compile
for p in (HERE/"run_serving.py",HERE/"runtime_study_prep.py",HERE/"plugin/sitecustomize.py"):
    py_compile.compile(str(p),doraise=True)
print("REUSE_SERVING_READY",flush=True)
