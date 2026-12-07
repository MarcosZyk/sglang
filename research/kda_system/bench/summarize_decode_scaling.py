"""Summarize one fixed-batch decode core sweep; Docker only."""
from pathlib import Path
import argparse, csv, gzip, hashlib, json, statistics, sys, tarfile
assert Path("/.dockerenv").exists()
PACKAGE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))
parser = argparse.ArgumentParser()
parser.add_argument("--run-root", type=Path, required=True)
parser.add_argument("--dest", type=Path, required=True)
parser.add_argument("--source-commit", required=True)
args = parser.parse_args()
args.dest.mkdir(parents=True, exist_ok=True)
CORES = (32, 48, 64, 80)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name, value):
    (args.dest/name).write_text(json.dumps(value, indent=2) + "\n")
def csvfile(name, rows):
    with (args.dest/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
statuses, rows, pairs, identities = {}, [], [], []
inputs, outputs, receipt_hashes = set(), set(), set()
for p in CORES:
    run = args.run_root/f"p{p}"
    load = run/"load0"
    status = json.loads((load/"status.json").read_text())
    restored = json.loads((run/"isolation/restored.json").read_text())
    ready = json.loads((run/"isolation/ready.json").read_text())
    snapshot = json.loads((run/"isolation/snapshot.json").read_text())
    assert status["complete"] and status["server_exited"] and not status["isolation_failure"]
    assert restored["complete"] and not restored["errors"] and not restored["affinity_mismatches"]
    assert ready["complete"] and not ready["audit"]["outside_userspace_overlap"]
    assert not (run/"isolation/session_error.json").exists()
    assert status["load"] == 0 and status["config"]["cores"] == p
    assert status["sample_count"] == 13 and len(status["pairs"]) == 3
    assert len(status["config"]["jobs"]) == 1
    job = status["config"]["jobs"][0]
    assert job["kind"] == "decode" and job["batch"] == 8 and job["length"] == 128
    assert job["contrast"] == ["Base", "FuseRow1"]
    raw = [json.loads(s) for s in (load/"raw_samples.jsonl").read_text().splitlines()]
    index = {r["sample"]:r for r in raw}
    assert len(index) == len(raw) == 13
    domains = [list(range(8,40)), list(range(48,80)), list(range(88,120))]
    worker_cpus = [domains[i%3][i//3] for i in range(p)]
    assert snapshot["worker_cpu_order"] == worker_cpus
    latencies_a, latencies_c, ratios, aa = [], [], [], []
    for pair in status["pairs"]:
        assert [a["role"] for a in pair["arms"]] == ["A1", "C", "A2"]
        samples = []
        for arm in pair["arms"]:
            assert len(arm["samples"]) == 1
            sample = index[arm["samples"][0]]
            assert sample["variant"] == arm["variant"] and sample["phase"] == "main"
            assert sample["coverage"] == {"extend":1, "decode":63, "batch":8,
                                           "input_length":128, "cached_tokens":0}
            assert sample["workers"]["worker_cpus"] == worker_cpus
            assert all(n == 1 for n in sample["workers"]["worker_affinity_counts"])
            assert all(v == 0 for d in sample["workspace_delta"] for v in d.values())
            inputs.add(sample["input_sha256"]); outputs.add(sample["output_sha256"])
            samples.append(sample)
        a1, c, a2 = [s["metrics"]["decode_operator_ms"] for s in samples]
        avg = (a1+a2)/2
        ratio, drift = avg/c, 100*abs(a1-a2)/avg
        latencies_a.append(avg); latencies_c.append(c); ratios.append(ratio); aa.append(drift)
        pairs.append(dict(cores=p, round=pair["round"], A1_ms=a1, C_ms=c, A2_ms=a2,
                          paired_speedup=ratio, aa_pct=drift))
    # Recompute operator means from every measured DECODE trace.
    traces = [json.loads(s) for s in (load/"layer_trace.jsonl").read_text().splitlines()]
    for sample in (r for r in raw if r["phase"] == "main"):
        selected = [t for t in traces if t["control"]["sample"] == sample["sample"]]
        assert [t["mode"] for t in selected] == ["EXTEND"] + ["DECODE"]*63
        assert all(t["tokens"] == t["batch_size"] == 8 and t["operator_calls"] == 1 for t in selected[1:])
        mean = statistics.mean(t["operator_ms"] for t in selected[1:])
        assert abs(mean-sample["metrics"]["decode_operator_ms"]) < 1e-12
    rows.append(dict(cores=p, batch=8, whole_head_tasks=256, value32_tasks_baseline=1024,
                     baseline_ms=statistics.median(latencies_a), candidate_ms=statistics.median(latencies_c),
                     paired_speedup=statistics.median(ratios),
                     median_aa_pct=statistics.median(aa), max_aa_pct=max(aa),
                     candidate_min_ms=min(latencies_c), candidate_max_ms=max(latencies_c),
                     pairs=3, decode_steps_per_arm=63))
    receipt_hashes.add(hashlib.sha256(json.dumps(status["native_receipt"],sort_keys=True).encode()).hexdigest())
    identities.append(dict(cores=p, image_digest=status["image_digest"],
        model_revision=status["model_revision"], runner_sha256=status["runner_sha256"],
        source_sha256=status["source_sha256"], worker_cpus=worker_cpus,
        environment=status["environment"], status_sha256=sha(load/"status.json"),
        restored_sha256=sha(run/"isolation/restored.json")))
    statuses[p] = status
assert len(inputs) == len(outputs) == len(receipt_hashes) == 1
base32, fused32 = rows[0]["baseline_ms"], rows[0]["candidate_ms"]
for row in rows:
    row["baseline_scaling_vs32"] = base32/row["baseline_ms"]
    row["candidate_scaling_vs32"] = fused32/row["candidate_ms"]
csvfile("kernel_scaling.csv", rows)
csvfile("kernel_pairs.csv", pairs)
write("kernel_scaling.json", {"rows":rows, "pairs":pairs, "metric":"decode_operator_ms",
    "absolute_scope":"B8 complete decode operator latency per actual batch step; first EXTEND excluded",
    "paired_formula":"median over 3 pairs of (A1+A2)/(2*C)",
    "cross_core_scope":"Different independent model processes; absolute latency ratios to P32",
    "aa_is_descriptive":True, "automatic_reruns":False})
# One captured real B8 step verifies task partitioning and state/output parity.
import torch
from runtime import decode
captures = sorted((args.run_root/"p32/load0/captures").glob("*/decode.pt"))
assert len(captures) == 1
capture = captures[0]
original = torch.load(capture, weights_only=False)["args"]
assert original[0].shape[0] == 8 and original[11].shape[1:] == (32,128,128)
active = original[12].long()
assert active.numel() == 8 and active.unique().numel() == 8 and (active >= 0).all()
def call(name):
    values = list(original)
    for i in (10,11): values[i] = values[i].clone()
    out, _ = decode.forward(values, name, False)
    return (out.clone(), values[10].index_select(0,active), values[11].index_select(0,active))
reference, checks = None, []
for p in CORES:
    torch.set_num_threads(p)
    for name in ("Base","FuseRow1"):
        call(name)
        before = dict(decode.COUNTERS)
        result = call(name)
        assert before == decode.COUNTERS
        if reference is None: reference = result
        equal = [torch.equal(x,y) for x,y in zip(result,reference)]
        finite = [bool(torch.isfinite(x).all()) for x in result]
        assert all(equal) and all(finite), (p,name,equal,finite)
        checks.append(dict(cores=p,variant=name,output_conv_state_state_bitwise=equal,
                           finite=finite,steady_workspace_growth_zero=True))
write("numerical_validation.json", {"complete":True,"model_loads":0,"performance_samples":0,
    "scope":"One captured actual B8 DECODE step, fresh identical mutable state per call, all 4 core counts",
    "reference":"Base at P32", "checks":checks, "capture_path":str(capture),
    "capture_sha256":sha(capture), "capture_bytes":capture.stat().st_size})
build = PACKAGE/"build/native/kda_decode_custom_20261202/kda_decode_custom_20261202.so"
write("provenance.json", {"source_commit":args.source_commit, "baseline_commit":"1b490de0ee9547274c160a99165c626b50bcd1ca",
    "decode_cpp_sha256":sha(PACKAGE/"native/decode.cpp"),"decode_binary_sha256":sha(build),
    "decode_runtime_sha256":sha(PACKAGE/"runtime/decode.py"),
    "input_sha256":next(iter(inputs)), "output_sha256":next(iter(outputs)),
    "input_file_sha256":sha(PACKAGE/"inputs/prompts_b16.json"),
    "configurations":identities, "native_receipt":statuses[32]["native_receipt"]})
# Raw clock, sample, server and isolation records, without large tensor captures.
rawdir = args.dest/"raw"; rawdir.mkdir(exist_ok=True)
archives = []
for p in CORES:
    run = args.run_root/f"p{p}"
    archive = rawdir/f"p{p}.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        for path in sorted(run.rglob("*")):
            if path.is_file() and "captures" not in path.relative_to(run).parts:
                tar.add(path,arcname=str(Path(f"p{p}")/path.relative_to(run)))
    archives.append(dict(path=str(archive.relative_to(args.dest)),bytes=archive.stat().st_size,
                         sha256=sha(archive),captures_excluded=True))
write("raw_manifest.json",{"archives":archives,
    "capture_files":[dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path))
                     for path in sorted((args.run_root/"p32/load0/captures").rglob("*.pt"))]})
# Exportable paper figure; points are medians, whiskers span the three candidate arm means.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"ps.fonttype":42})
fig, ax = plt.subplots(figsize=(5.4,3.4))
for field,label,marker in (("baseline_ms","Base","o"),("candidate_ms","FuseRow1","s")):
    ax.plot(CORES,[r[field]*1000 for r in rows],marker=marker,label=label)
ax.errorbar(CORES,[r["candidate_ms"]*1000 for r in rows],
    yerr=[[1000*(r["candidate_ms"]-r["candidate_min_ms"]) for r in rows],
          [1000*(r["candidate_max_ms"]-r["candidate_ms"]) for r in rows]],
    fmt="none",capsize=3,color="C1",alpha=.65)
ax.set(xlabel="Physical CPU cores",ylabel="Decode operator latency (µs / B8 step)",
       xticks=CORES)
ax.grid(alpha=.2); ax.legend(frameon=False); fig.tight_layout()
for suffix in ("pdf","svg","png"): fig.savefig(args.dest/f"kernel_latency.{suffix}",dpi=180)
plt.close(fig)
latex = ["\\begin{tabular}{r r r r r}","\\toprule",
    "Cores & Base ($\\mu$s) & FuseRow1 ($\\mu$s) & Base/Fuse & Fuse scale \\\\",
    "\\midrule"]
for r in rows:
    latex.append(f'{r["cores"]} & {r["baseline_ms"]*1000:.2f} & {r["candidate_ms"]*1000:.2f} & {r["paired_speedup"]:.3f} & {r["candidate_scaling_vs32"]:.3f} \\\\')
latex += ["\\bottomrule","\\end{tabular}"]
(args.dest/"kernel_table.tex").write_text("\n".join(latex)+"\n")
print(json.dumps({"complete":True,"kernel_rows":rows,"numerical_checks":len(checks)},indent=2))
