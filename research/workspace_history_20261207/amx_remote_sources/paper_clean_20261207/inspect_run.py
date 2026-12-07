"""Small read-only progress view; never changes or selects measurements."""
from pathlib import Path
import argparse,json,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("root");p.add_argument("--load",type=int);a=p.parse_args()
root=Path(a.root)
folders=sorted(root.glob("load*"))
if a.load is not None:folders=[root/("load"+str(a.load))]
for folder in folders:
 if not (folder/"status.json").exists():continue
 s=json.loads((folder/"status.json").read_text())
 print("LOAD",s["load"],"complete",s["complete"],"warmups",len(s["warmups"]),"pairs",len(s["pairs"]),"error",s.get("error"),flush=True)
 raw={r["sample"]:r for r in map(json.loads,(folder/"raw_samples.jsonl").read_text().splitlines())}
 for pair in s["pairs"][-3:]:
  metrics={}
  for name in ("prefill_kernel_ms","decode_operator_ms","layer1_ms"):
   if name not in raw[pair["arms"][0]["samples"][0]]["metrics"]:continue
   x,c,y=[statistics.median(raw[k]["metrics"][name] for k in arm["samples"]) for arm in pair["arms"]]
   metrics[name]={"AA_pct":round(200*abs(x-y)/(x+y),3),"paired_x":round(.5*(x+y)/c,4)}
  print(pair["case"],pair["round"],metrics,flush=True)
