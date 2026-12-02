"""Generate isolated serving controls from the existing fixed-arm harness."""
from pathlib import Path
import hashlib
import json
import os
import shutil

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
OLD = ROOT / "research/kda_system/head_graph_ablation_20261201/value_only_serving_20261201"
ORIGINAL = ROOT / ".cache/torch_extensions/kda_graph_prep_ab_20261201/kda_graph_prep_ab_20261201.cpp"
BASE = ROOT / "research/kda_system/gpu_graph_ab_v2_20261201/kda_graph_ab_v2.cpp"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
os.environ["MAX_JOBS"] = "4"
from torch.utils.cpp_extension import load
flags = ["-O3", "-march=native", "-DCPU_CAPABILITY_AVX512", "-fopenmp"]

for observer in (False, True):
    graph = "kda_graph_head_diag_profile" if observer else "kda_graph_head_diag"
    name = graph + "_20261201"
    build = ROOT / ".cache/torch_extensions" / name
    build.mkdir(parents=True, exist_ok=True)
    text = ORIGINAL.read_text()
    text = text.replace("variant<=3", "variant<=4").replace("core_variant<=3", "core_variant<=4")
    text = text.replace("kda_graph_prep_ab", graph)
    text = text.replace('name="kda_cache_team::prefill";', 'name="kda_head_diagnostic::prefill";')
    old_arm = """  } else {
    // Value-only parallelism: both workers repeat preparation locally.
    name="kda_head_diagnostic::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(2),int64_t(1),int64_t(0),
          int64_t(1),int64_t(0),true};
  }
"""
    new_arm = """  } else if(variant==3) {
    name="kda_head_diagnostic::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(2),int64_t(1),int64_t(0),
          int64_t(1),int64_t(0),true};
  } else {
    // Replicated W8: same batching as T, no cross-worker dependency.
    name="kda_head_diagnostic::prefill";
    args={q,k,v,gate_or_prefix,beta,state,idx,cu,
          int64_t(32),int64_t(2),int64_t(8),int64_t(0),
          int64_t(2),int64_t(0),true};
  }
"""
    assert text.count(old_arm) == 1
    text = text.replace(old_arm, new_arm)
    if observer:
        text = text.replace('name="kda_head_diagnostic::prefill";',
                            'name="kda_head_diagnostic::profile_prefill";')
        old_cache = "std::unordered_map<const void*, PackedEntry> weight_cache;"
        assert text.count(old_cache) == 1
        text = text.replace(old_cache, old_cache+"\nthread_local at::Tensor last_worker_metrics;")
        old_return = """  const bool has_phases=variant==0 && !is_decode;
  TORCH_CHECK(args.size()==(has_phases?3:2) &&
              args[0].isTensor() && args[1].isTensor(),
              "KDA core return contract");
  return {args[0].toTensor(),args[1].toTensor()};"""
        new_return = """  const bool has_phases=variant==0 && !is_decode;
  const bool has_workers=variant>=2 && !is_decode && q.size(0)>16;
  TORCH_CHECK(args.size()==((has_phases||has_workers)?3:2) &&
              args[0].isTensor() && args[1].isTensor(),
              "KDA core return contract");
  last_worker_metrics=has_workers?args[2].toTensor():at::Tensor();
  return {args[0].toTensor(),args[1].toTensor()};"""
        assert text.count(old_return) == 1
        text = text.replace(old_return, new_return)
        end = "\n}\nTORCH_LIBRARY("+graph+",m) {"
        assert text.count(end) == 1
        text = text.replace(end, """
at::Tensor take_worker_metrics(const at::Tensor& anchor) {
  (void)anchor;
  auto result=last_worker_metrics;
  last_worker_metrics=at::Tensor();
  return result;
}
}
TORCH_LIBRARY("""+graph+""",m) {""")
        schema = ' m.def("reserve_forward_workspace(Tensor anchor, int tokens, int heads) -> int");'
        assert text.count(schema) == 1
        text = text.replace(schema, schema+'\n m.def("take_worker_metrics(Tensor anchor) -> Tensor");')
        impl = ' m.impl("reserve_forward_workspace",'+graph+'::reserve_forward_workspace);'
        assert text.count(impl) == 1
        text = text.replace(impl, impl+'\n m.impl("take_worker_metrics",'+graph+'::take_worker_metrics);')
    generated = build / (name+".cpp")
    generated.write_text(text)
    binary = load(name=name, sources=[str(generated)], build_directory=str(build),
                  extra_cflags=flags, extra_ldflags=["-fopenmp"],
                  is_python_module=False, verbose=True)
    receipt = {
        "test_only": True, "observer": observer, "source_sha256": sha(BASE),
        "previous_generated_source_sha256": sha(ORIGINAL),
        "generated_sha256": sha(generated), "binary_sha256": sha(binary), "flags": flags,
        "diagnostic_core_receipt": json.loads(
            (ROOT / ".cache/torch_extensions/kda_head_diagnostic_20261201/receipt.json").read_text()),
    }
    (build / "receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
    print("DIAG_GRAPH_BUILT", name, sha(binary), flush=True)

runner = (OLD / "run_prep_serving.py").read_text()
runner = runner.replace('choices=("head_value_only", "head_team")',
                        'choices=("head_value_only", "head_team", "head_private_window")')
runner = runner.replace('args = parser.parse_args()', """parser.add_argument("--requests", type=int, default=6)
parser.add_argument("--warmups", type=int, default=3)
args = parser.parse_args()
GRAPH_NAME = ("kda_graph_head_diag_profile" if os.environ.get("AMX_HEAD_DIAG_OBSERVER")=="1"
              else "kda_graph_head_diag")+"_20261201"
""")
runner = runner.replace('reports/kda_system/head_graph_ablation_20261201/value_only_serving_20261201',
                        'reports/kda_system/intra_head_diagnosis_20261201/serving')
runner = runner.replace('VARIANTS = ("head_value_only", "head_team")',
                        'VARIANTS = ("head_value_only", "head_team", "head_private_window")')
runner = runner.replace('variant in ("head_team", "head_value_only")',
                        'variant in VARIANTS')
runner = runner.replace('ROOT / ".cache/torch_extensions/kda_graph_prep_ab_20261201/receipt.json"',
                        'ROOT / ".cache/torch_extensions" / GRAPH_NAME / "receipt.json"')
runner = runner.replace('for rep in range(3):', 'for rep in range(args.warmups):')
runner = runner.replace('for rep in range(6):', 'for rep in range(args.requests):')
runner = runner.replace('"complete": False,', '"complete": False, "measurement_kind": "observer" if os.environ.get("AMX_HEAD_DIAG_OBSERVER")=="1" else "phase_wall",')
(HERE / "run_prep_serving.py").write_text(runner)

runtime = (OLD / "runtime_study_prep.py").read_text()
runtime = runtime.replace('VARIANTS = {"head_value_only": 3, "head_team": 2}',
                          'VARIANTS = {"head_value_only": 3, "head_team": 2, "head_private_window": 4}')
old_load = """    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_graph_prep_ab_20261201/kda_graph_prep_ab_20261201.so"))
    graph = torch.ops.kda_graph_prep_ab"""
new_load = """    observer = os.environ.get("AMX_HEAD_DIAG_OBSERVER")=="1"
    graph_name = "kda_graph_head_diag_profile" if observer else "kda_graph_head_diag"
    torch.ops.load_library(str(ROOT / ".cache/torch_extensions/kda_head_diagnostic_20261201/kda_head_diagnostic_20261201.so"))
    torch.ops.load_library(str(ROOT / ".cache/torch_extensions" / (graph_name+"_20261201") / (graph_name+"_20261201.so")))
    graph = getattr(torch.ops, graph_name)"""
assert runtime.count(old_load) == 1
runtime = runtime.replace(old_load, new_load)
runtime = runtime.replace('args[-2] not in (2, 3)', 'args[-2] not in (2, 3, 4)')
old_result = """        output, times = base_forward(*values)
        record["operator_wall_ms"]"""
new_result = """        output, times = base_forward(*values)
        if observer:
            workers = graph.take_worker_metrics(output)
            if workers is not None and workers.numel():
                record.setdefault("worker_profiles", []).append(workers.tolist())
        record["operator_wall_ms"]"""
assert runtime.count(old_result) == 1
runtime = runtime.replace(old_result, new_result)
(HERE / "runtime_study_prep.py").write_text(runtime)
plugin = (OLD / "plugin/sitecustomize.py").read_text()
plugin = plugin.replace('head_graph_ablation_20261201/value_only_serving_20261201',
                        'intra_head_diagnosis_20261201')
(HERE / "plugin").mkdir(exist_ok=True)
(HERE / "plugin/sitecustomize.py").write_text(plugin)
receipt = {str(p.relative_to(HERE)): sha(p) for p in
           (HERE / "run_prep_serving.py", HERE / "runtime_study_prep.py", HERE / "plugin/sitecustomize.py")}
(HERE / "serving_harness_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
print("SERVING_HARNESS_GENERATED", json.dumps(receipt), flush=True)
