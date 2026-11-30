"""Summarize the isolated vector-normalization A/B without hiding A/A failures."""
from pathlib import Path
import json
import math
import statistics as st
import sys

folder = Path(sys.argv[1])
runs = [json.loads(p.read_text()) for p in sorted(folder.glob("vecnorm_2x4k_rep*.json"))]
assert len(runs) == 3
for run in runs:
    assert run["complete"] and len(run["windows"]) == 11 and len(run["profile_windows"]) == 7
    assert run["pool_after"]["misses"] == 0
    assert all(x["bitwise"] for x in run["validation"]["normal_profile"].values())
    assert all(x["bitwise"] for x in run["validation"]["vector_profile_vs_vector"].values())
assert len({json.dumps(x["binaries_sha256"], sort_keys=True) for x in runs}) == 1
assert len({x["trace_sha256"] for x in runs}) == 1
def value(window, label):
    return window["samples"][label]["median_ms"]
def aa(a, b):
    return abs(a-b)/((a+b)/2)*100
def reference(window):
    return (value(window,"normal_A")+value(window,"normal_B"))/2
def candidate(window):
    return (value(window,"vector_A")+value(window,"vector_B"))/2
def gmean(values):
    return math.exp(st.mean(math.log(v) for v in values))
print("rep | normal median | vector median | paired ratio | normal A/A median/max | vector A/A median/max")
ratios=[]
for run in runs:
    windows=run["windows"]
    normal_aa=[aa(value(w,"normal_A"),value(w,"normal_B")) for w in windows]
    vector_aa=[aa(value(w,"vector_A"),value(w,"vector_B")) for w in windows]
    speedups=[reference(w)/candidate(w) for w in windows]
    ratios.append(st.median(speedups))
    print(run["rep"], f"{st.median(reference(w) for w in windows):.3f}",
          f"{st.median(candidate(w) for w in windows):.3f}",
          f"{st.median(speedups):.4f}",
          f"{st.median(normal_aa):.2f}/{max(normal_aa):.2f}%",
          f"{st.median(vector_aa):.2f}/{max(vector_aa):.2f}%")
print("process-median paired-ratio geometric mean:",f"{gmean(ratios):.4f}")
all_profile=[w for run in runs for w in run["profile_windows"]]
for arm in ("normal_profile","vector_profile"):
    phase=[sum(c["qk_gate_ms"] for c in w["arms"][arm]) for w in all_profile]
    envelope=[sum(c["envelope_ms"] for c in w["arms"][arm]) for w in all_profile]
    print(arm,"phase median",f"{st.median(phase):.3f}ms",
          "envelope median",f"{st.median(envelope):.3f}ms")
print("vector validation",runs[0]["validation"]["vector"])
