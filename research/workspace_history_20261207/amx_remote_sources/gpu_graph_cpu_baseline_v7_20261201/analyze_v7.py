"""Summarize V6/V7 BF16 scale/store A/B and A/A controls."""
from pathlib import Path
import json
import statistics as st
import sys

runs=[json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("v7_2x4k_rep*.json"))]
assert len(runs)==3
for run in runs:
    assert run["complete"] and len(run["windows"])==11 and len(run["profile_windows"])==7
    assert run["pool_after"]["misses"]==0
def v(window,label):
    return window["samples"][label]["median_ms"]
def pair(window,arm):
    return (v(window,arm+"_A")+v(window,arm+"_B"))/2
def aa(x,y):
    return abs(x-y)/((x+y)/2)*100
print("rep | v6 ms | v7 ms | ratio | v6 A/A max | v7 A/A max | Q norm v6/v7 | K norm v6/v7")
for run in runs:
    w=run["windows"];p=run["profile_windows"]
    print(run["rep"],f"{st.median(pair(x,'v6') for x in w):.3f}",
          f"{st.median(pair(x,'v7') for x in w):.3f}",
          f"{st.median(pair(x,'v6')/pair(x,'v7') for x in w):.4f}",
          f"{max(aa(v(x,'v6_A'),v(x,'v6_B')) for x in w):.2f}%",
          f"{max(aa(v(x,'v7_A'),v(x,'v7_B')) for x in w):.2f}%",
          f"{st.median(x['arms']['v6']['q_norm_ms'] for x in p):.3f}/{st.median(x['arms']['v7']['q_norm_ms'] for x in p):.3f}",
          f"{st.median(x['arms']['v6']['k_norm_ms'] for x in p):.3f}/{st.median(x['arms']['v7']['k_norm_ms'] for x in p):.3f}")
