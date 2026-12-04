"""Choose from completed screens; retain frozen S3 for gains below 3%."""
from pathlib import Path
import collections,json,statistics
assert Path("/.dockerenv").exists()
from common import ROOT,HERE
DEST=ROOT/"reports/kda_system/adaptive_core_20261204"
allfiles=sorted(DEST.glob("screen_c*_seed*.json"))+sorted(DEST.glob("team_screen_c*_seed*.json"))
assert len(allfiles)==24
scores=collections.defaultdict(lambda:collections.defaultdict(list))
for p in allfiles:
 r=json.loads(p.read_text());assert r["complete"]
 for pair in r["pairs"]:scores[r["cores"]][pair["variant"]].append(pair["speedup"])
result={"complete":True,"rule":"Median screening paired speedup, four candidates; retain frozen S3 when best <=1.03. Three independent confirm seeds20/21/22. All samples retained. Screen is exploratory and does not satisfy AA<=5%.","by_core":{}}
for n in (32,48,64,80):
 s={name:statistics.median(v) for name,v in scores[n].items()}
 assert len(s)==4 and all(len(v)==15 for v in scores[n].values())
 best=max(s,key=s.get)
 result["by_core"][str(n)]={"variant":best if s[best]>1.03 else "frozen","screen_median_speedups":s}
(DEST/"final_selection.json").write_text(json.dumps(result,indent=2)+"\n")
print("ADAPTIVE_FINAL_SELECTION",json.dumps(result),flush=True)
