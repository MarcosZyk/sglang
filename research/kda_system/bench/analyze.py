"""Direct paired statistics for one completed configuration; Docker only."""
from pathlib import Path
import argparse
import csv
import json
import statistics
import hashlib
import os
import tarfile
assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("folder", help="run_once output load0 directory")
parser.add_argument("--kernel-export", type=Path, help="Export C++ decode kernel and outer operator paired results")
parser.add_argument("--decode-export", type=Path, help="Export one fixed-core decode batch sweep after isolation restoration")
parser.add_argument("--capture", type=Path, help="Existing B8 fixture for untimed batch arithmetic/state validation")
args = parser.parse_args()
root = Path(args.folder)
status = json.loads((root / "status.json").read_text())
assert status["complete"], "Incomplete or unclean run cannot be summarized as complete"
assert not status.get("isolation_failure")
raw = [json.loads(line) for line in (root / "raw_samples.jsonl").read_text().splitlines()]
index = {r["sample"]: r for r in raw}
assert len(index) == len(raw) == status["sample_count"]
records = []
undefined_metrics = []
for pair in status["pairs"]:
    arms = pair["arms"]
    assert [arm["role"] for arm in arms] == ["A1", "C", "A2"]
    samples = [[index[key] for key in arm["samples"]] for arm in arms]
    selected = sum(samples, [])
    assert all(r["case"] == pair["case"] and r["phase"] == "main" for r in selected)
    assert len({r["input_sha256"] for r in selected}) == 1
    assert len({r["output_sha256"] for r in selected}) == 1
    assert all(v == 0 for r in selected
               for i in r.get("workspace_measured_indices",range(len(r["workspace_delta"])))
               for v in r["workspace_delta"][i].values())
    for metric in samples[0][0]["metrics"]:
        a, c, b = [statistics.median(r["metrics"][metric] for r in arm) for arm in samples]
        if metric == "e2e_decode_ms" and all(r["job"]["kind"] == "prefill" for r in selected):
            assert a == c == b == 0, "Single-token prefill has no decode interval"
            undefined_metrics.append(dict(case=pair["case"],metric=metric,round=pair["round"],
                reason="No decode interval; zero durations remain in raw data, speedup is undefined"))
            continue
        assert min(a, c, b) > 0
        records.append(dict(case=pair["case"], metric=metric, round=pair["round"],
                            baseline=arms[0]["variant"], candidate=arms[1]["variant"],
                            A1=a, C=c, A2=b, ratio=(a+b)/(2*c),
                            aa_pct=100*abs(a-b)/((a+b)/2)))
rows = []
for case, metric in sorted({(r["case"], r["metric"]) for r in records}):
    paired = [r for r in records if (r["case"], r["metric"]) == (case, metric)]
    rows.append(dict(case=case, metric=metric, baseline=paired[0]["baseline"],
                     candidate=paired[0]["candidate"],
                     baseline_ms=statistics.median((r["A1"]+r["A2"])/2 for r in paired),
                     candidate_ms=statistics.median(r["C"] for r in paired),
                     paired_ratio=statistics.median(r["ratio"] for r in paired),
                     median_aa_pct=statistics.median(r["aa_pct"] for r in paired),
                     max_aa_pct=max(r["aa_pct"] for r in paired), pairs=len(paired)))
(root / "paired.json").write_text(json.dumps({
    "rows": rows, "pairs": records, "undefined_metrics": undefined_metrics, "model_loads": 1,
    "formula": "pair (A1+A2)/(2*C), median over explicit pairs",
    "aa_is_descriptive": True, "automatic_reruns": False
}, indent=2) + "\n")
if rows:
    with (root / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print("PAIR_SUMMARY_COMPLETE", len(rows), flush=True)

if args.kernel_export:
    dest=args.kernel_export;dest.mkdir(parents=True,exist_ok=True)
    run=root.parent
    restored=json.loads((run/"isolation/restored.json").read_text())
    assert restored["complete"] and not restored["errors"] and not restored["affinity_mismatches"]
    assert status["config"]["decode_cpp_clock"] and not any(status["config"].get(k)
        for k in ("decode_diagnostics","decode_cost_diagnostics","decode_design_diagnostics"))
    assert status["config"].get("decode_cache_policy")=="cold_all","Paper export requires explicit per-call cold cache"
    traces=[json.loads(x) for x in (root/"layer_trace.jsonl").read_text().splitlines()]
    model_traces=[json.loads(x) for x in (root/"model_trace.jsonl").read_text().splitlines()]
    assert all(t.get("decode_cache_policy")=="cold_all" and t.get("cold_decode_calls")==20
        for t in model_traces if t["mode"]=="DECODE")
    if status["config"].get("fixed_projection"):
        assert all(t.get("gate_projection")=="fixed_team_amx" and t.get("gate_projection_verified_modules_for_batch")==20
            for t in model_traces if t["mode"]=="DECODE")
    exported=[]
    for job in status["config"]["jobs"]:
        assert job["kind"]=="decode" and job["contrast"]==["Base","FuseRow1"]
        for sample in (r for r in raw if r["case"]==job["id"] and r["phase"]=="main"):
            ts=[t for t in traces if t["control"]["sample"]==sample["sample"]]
            assert [t["mode"] for t in ts]==["EXTEND"]+["DECODE"]*63
            assert all(t["tokens"]==t["batch_size"]==job["batch"] and t["operator_calls"]==1
                and t["decode_cpp_recorded_calls"]==20 and 0<t["decode_cpp_kernel_ms"]<=t["operator_ms"] for t in ts[1:])
            assert all("cost_report" not in t and "design_report" not in t and "decode_native_diagnostic_ms" not in t for t in ts)
            assert all(t["decode_cache"]["policy"]=="cold_all" and t["decode_cache"]["flushed_bytes"]>0
                and t["decode_cache"]["active_slots"]==job["batch"]
                and t["decode_cache"]["outside_cpp_clock"] and t["decode_cache"]["no_team_prime"] for t in ts[1:])
            assert abs(statistics.mean(t["decode_cpp_kernel_ms"] for t in ts[1:])-sample["metrics"]["decode_cpp_kernel_ms"])<1e-12
        cpp=next(r for r in rows if r["case"]==job["id"] and r["metric"]=="decode_cpp_kernel_ms")
        outer=next(r for r in rows if r["case"]==job["id"] and r["metric"]=="decode_operator_ms")
        saved=statistics.median(((p["A1"]+p["A2"])/2-p["C"])*1000 for p in records
            if p["case"]==job["id"] and p["metric"]=="decode_cpp_kernel_ms")
        exported.append({"cores":status["config"]["cores"],"batch":job["batch"],
            "cpp_base_us":cpp["baseline_ms"]*1000,"cpp_fuse_us":cpp["candidate_ms"]*1000,
            "cpp_paired_speedup":cpp["paired_ratio"],"cpp_paired_saved_us":saved,
            "cpp_aa_median_pct":cpp["median_aa_pct"],"cpp_aa_max_pct":cpp["max_aa_pct"],
            "outer_base_us":outer["baseline_ms"]*1000,"outer_fuse_us":outer["candidate_ms"]*1000,
            "outer_paired_speedup":outer["paired_ratio"],"pairs":cpp["pairs"]})
    (dest/"kernel_cpp.json").write_text(json.dumps({"complete":True,"rows":exported,
        "cache_policy":"cold_all","outer_metrics_include_cache_preparation":True,
        "primary_metric":"decode_cpp_kernel_ms","scope":"C++ forward body, including checks, all stages and OpenMP fork/join; Python and torch.ops/C10 bridge excluded",
        "timer":"two steady_clock timestamps, fixed thread-local storage, read after model timer",
        "aa_is_descriptive":True,"automatic_reruns":False},indent=2)+"\n")
    for name,values in (("kernel_cpp.csv",exported),("kernel_pairs.csv",[p for p in records
            if p["metric"] in ("decode_cpp_kernel_ms","decode_operator_ms")])):
        with (dest/name).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    (dest/"provenance.json").write_text(json.dumps({"config":status["config"],
        "source_sha256":status["source_sha256"],"native_receipt":status["native_receipt"],
        "openmp_library_sha256":status["openmp_library_sha256"],
        "input_sha256":status["input_sha256"],"output_sha256":status["output_sha256"],
        "model_revision":status["model_revision"],"image_digest":status["image_digest"],
        "analyzer_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "restoration_complete":True},indent=2)+"\n")
    archive=dest/f'raw_p{status["config"]["cores"]}.tar.gz'
    with tarfile.open(archive,"w:gz") as tar:tar.add(run,arcname=run.name)
    (dest/"raw_manifest.json").write_text(json.dumps({"archives":[{"path":archive.name,
        "bytes":archive.stat().st_size,"sha256":hashlib.sha256(archive.read_bytes()).hexdigest()}]},indent=2)+"\n")
    print(json.dumps({"complete":True,"kernel_cpp_rows":exported},indent=2),flush=True)

if args.decode_export:
    assert args.capture, "Existing B8 fixture required for batch validation"
    dest=args.decode_export;dest.mkdir(parents=True,exist_ok=True)
    run=root.parent;package=Path(__file__).resolve().parent.parent
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def write(name,value):
        (dest/name).write_text(json.dumps(value,indent=2)+"\n")
    restored=json.loads((run/"isolation/restored.json").read_text())
    assert restored["complete"] and not restored["errors"] and not restored["affinity_mismatches"]
    assert not (run/"isolation/session_error.json").exists()
    jobs=status["config"]["jobs"];by_case={j["id"]:j for j in jobs}
    assert status["config"]["cores"]==64 and [j["batch"] for j in jobs]==[1,2,4,8,16]
    assert all(j["kind"]=="decode" and j["length"]==128 and j["contrast"]==["Base","FuseRow1"] for j in jobs)
    assert status["sample_count"]==65 and len(status["pairs"])==15
    assert status["openmp_runtime"]=="iomp" and status["server_exited"]
    assert not status["config"].get("decode_cost_diagnostics") and not status["config"].get("decode_diagnostics")
    assert os.environ.get("LD_PRELOAD")=="/opt/.venv/lib/libiomp5.so"
    assert sha(os.environ["LD_PRELOAD"])==status["openmp_library_sha256"]
    traces=[json.loads(x) for x in (root/"layer_trace.jsonl").read_text().splitlines()]
    kernel_rows=[];distributions=[]
    for job in jobs:
        case=job["id"];B=job["batch"]
        selected=[r for r in raw if r["case"]==case and r["phase"]=="main"]
        assert len(selected)==9 and len({r["input_sha256"] for r in selected})==len({r["output_sha256"] for r in selected})==1
        for sample in selected:
            ts=[t for t in traces if t["control"]["sample"]==sample["sample"]]
            assert [t["mode"] for t in ts]==["EXTEND"]+["DECODE"]*63
            assert all(t["tokens"]==t["batch_size"]==B and t["operator_calls"]==1 for t in ts[1:])
            assert all("cost_report" not in t and "task_audit" not in t and "native_dispatch_ms" not in t for t in ts)
            assert abs(statistics.mean(t["operator_ms"] for t in ts[1:])-sample["metrics"]["decode_operator_ms"])<1e-12
            assert sample["coverage"]=={"extend":1,"decode":63,"batch":B,"input_length":128,"cached_tokens":0}
            assert sample["workers"]["threads"]==64 and all(n==1 for n in sample["workers"]["worker_affinity_counts"])
        paired=next(r for r in rows if r["case"]==case and r["metric"]=="decode_operator_ms")
        cvals=[r["metrics"]["decode_operator_ms"] for r in selected if r["variant"]=="FuseRow1"]
        kernel_rows.append({"cores":64,"batch":B,"base_us":paired["baseline_ms"]*1000,
            "fuse_us":paired["candidate_ms"]*1000,"paired_speedup":paired["paired_ratio"],
            "median_aa_pct":paired["median_aa_pct"],"max_aa_pct":paired["max_aa_pct"],
            "fuse_request_min_us":min(cvals)*1000,"fuse_request_max_us":max(cvals)*1000,
            "whole_head_tasks":B*32,"base_value32_tasks":B*128,
            "fuse_max_heads_per_worker":(B*32+63)//64,"pairs":paired["pairs"]})
        for variant in ("Base","FuseRow1"):
            vals=[t["operator_ms"]*1000 for t in traces if t["control"]["case"]==case and
                t["control"]["phase"]=="main" and t["mode"]=="DECODE" and t["control"]["variant"]==variant]
            assert len(vals)==(378 if variant=="Base" else 189)
            distributions.append({"batch":B,"variant":variant,"steps":len(vals),
                "mean_us":statistics.mean(vals),"median_us":statistics.median(vals),
                "max_us":max(vals),"steps_over_1ms":sum(v>1000 for v in vals)})
    write("kernel_batches.json",{"complete":True,"rows":kernel_rows,"model_loads":1,
        "metric":"Full decode operator and dispatch per actual batch step",
        "paired_formula":"median over 3 A/C/A pairs of (A1+A2)/(2*C)",
        "aa_is_descriptive":True,"automatic_reruns":False})
    write("kernel_step_distribution.json",{"rows":distributions,"all_samples_preserved":True})
    for name,export_rows in (("kernel_batches.csv",kernel_rows),("kernel_pairs.csv",
            [{**r,"batch":by_case[r["case"]]["batch"],"cores":64} for r in records if r["metric"]=="decode_operator_ms"])):
        with (dest/name).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(export_rows[0]));writer.writeheader();writer.writerows(export_rows)
    # No model load or performance sampling: independent mutable state per call.
    import sys
    sys.path.insert(0,str(package))
    import torch
    from runtime import decode
    torch.set_num_threads(64);torch.set_num_interop_threads(1)
    original=torch.load(args.capture,weights_only=False)["args"]
    assert original[0].size(0)==original[12].numel()==8
    active=original[12].long();assert active.unique().numel()==8 and (active>=0).all()
    checks=[]
    for B in (1,2,4,8,16):
        selection=torch.arange(B)%8;prepared=list(original)
        for i in range(4):prepared[i]=original[i].index_select(0,selection)
        for i in (10,11):prepared[i]=original[i].index_select(0,active.index_select(0,selection))
        prepared[12]=torch.arange(B,dtype=torch.int64)
        def call(name):
            values=list(prepared)
            for i in (10,11):values[i]=prepared[i].clone()
            output,_=decode.forward(values,name,False)
            return output.clone(),values[10].clone(),values[11].clone()
        call("Base");before=dict(decode.COUNTERS);reference=call("Base")
        candidate=call("FuseRow1");assert before==decode.COUNTERS
        equal=[torch.equal(x,y) for x,y in zip(reference,candidate)]
        finite=[bool(torch.isfinite(x).all()) for x in candidate]
        assert all(equal) and all(finite),(B,equal,finite)
        checks.append({"batch":B,"output_conv_state_recurrent_state_bitwise":equal,
            "finite":finite,"workspace_growth_zero":True,
            "fixture_construction":"Real B8 prefix" if B<=8 else "Two real B8 copies with independent mutable state slots"})
    write("numerical_validation.json",{"complete":True,"model_loads":0,"performance_samples":0,
        "cores_setting":64,"runtime":"iomp","wait_policy":os.environ.get("OMP_WAIT_POLICY"),
        "reference":"Base/P64 on identical constructed input and fresh state",
        "capture_path":str(args.capture),"capture_sha256":sha(args.capture),"checks":checks,
        "scope":"Batch task/arithmetic validation; no physical-core performance or full-service tensor parity claim"})
    audits=[json.loads(x) for x in (run/"isolation/audits.jsonl").read_text().splitlines()]
    overlap=max(len(a["outside_userspace_overlap"]) for a in audits);assert overlap==0
    write("provenance.json",{"source_sha256":status["source_sha256"],"native_receipt":status["native_receipt"],
        "analyzer_sha256":sha(Path(__file__)),"config":status["config"],"openmp_library_sha256":status["openmp_library_sha256"],
        "input_sha256":status["input_sha256"],"output_sha256":status["output_sha256"],
        "model_revision":status["model_revision"],"image_digest":status["image_digest"],
        "outside_userspace_overlap_max":overlap,"restoration_complete":True})
    archive=dest/"raw_p64.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:tar.add(run,arcname=run.name)
    write("raw_manifest.json",{"archives":[{"path":archive.name,"bytes":archive.stat().st_size,"sha256":sha(archive)}],
        "existing_fixture":{"path":str(args.capture),"sha256":sha(args.capture)}})
    latex=["\\begin{tabular}{r r r r}","\\toprule","Batch & Base ($\\mu$s) & FuseRow1 ($\\mu$s) & Speedup \\\\","\\midrule"]
    for r in kernel_rows:
        latex.append(f'{r["batch"]} & {r["base_us"]:.2f} & {r["fuse_us"]:.2f} & {r["paired_speedup"]:.3f} \\\\')
    latex+=["\\bottomrule","\\end{tabular}"]
    (dest/"kernel_table.tex").write_text("\n".join(latex)+"\n")
    print(json.dumps({"complete":True,"rows":kernel_rows,"numerical_checks":len(checks),"restoration_passed":True},indent=2),flush=True)
