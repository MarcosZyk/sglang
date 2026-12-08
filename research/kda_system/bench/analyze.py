"""Direct paired statistics for one completed configuration; Docker only."""
from pathlib import Path
import argparse
import csv
import json
import statistics
assert Path("/.dockerenv").exists()
parser = argparse.ArgumentParser()
parser.add_argument("folder", help="run_once output load0 directory")
args = parser.parse_args()
root = Path(args.folder)
status = json.loads((root / "status.json").read_text())
assert status["complete"], "Incomplete or unclean run cannot be summarized as complete"
assert not status.get("isolation_failure")
raw = [json.loads(line) for line in (root / "raw_samples.jsonl").read_text().splitlines()]
index = {r["sample"]: r for r in raw}
assert len(index) == len(raw) == status["sample_count"]
records = []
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
    "rows": rows, "pairs": records, "model_loads": 1,
    "formula": "pair (A1+A2)/(2*C), median over explicit pairs",
    "aa_is_descriptive": True, "automatic_reruns": False
}, indent=2) + "\n")
if rows:
    with (root / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
print("PAIR_SUMMARY_COMPLETE", len(rows), flush=True)
