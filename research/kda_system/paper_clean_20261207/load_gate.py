"""Early Stage0 rejection; a passing load alone is never a publication result."""
from pathlib import Path
import argparse,json,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("folder");a=p.parse_args()
folder=Path(a.folder);status=json.loads((folder/"status.json").read_text())
assert status["complete"],status.get("error")
raw={r["sample"]:r for r in map(json.loads,(folder/"raw_samples.jsonl").read_text().splitlines())}
rows=[]
for pair in status["pairs"]:
 arms=[[raw[s] for s in arm["samples"]] for arm in pair["arms"]]
 for metric in ("prefill_kernel_ms","decode_operator_ms","layer1_ms"):
  if metric not in arms[0][0]["metrics"]:continue
  x,c,y=[statistics.median(r["metrics"][metric] for r in arm) for arm in arms]
  rows.append({"case":pair["case"],"metric":metric,"round":pair["round"],"aa_pct":200*abs(x-y)/(x+y)})
summary=[]
for case,metric in sorted({(r["case"],r["metric"]) for r in rows}):
 values=[r["aa_pct"] for r in rows if (r["case"],r["metric"])==(case,metric)]
 assert len(values)==5
 summary.append({"case":case,"metric":metric,"median_aa_pct":statistics.median(values),
                 "max_aa_pct":max(values),"passed":max(values)<=5 and statistics.median(values)<=2})
result={"complete":True,"single_load_only":True,"passed":all(r["passed"] for r in summary),
        "rows":rows,"summary":summary,"scope":"Stage0 early gate, never replaces the required three-load acceptance."}
(folder/"early_gate.json").write_text(json.dumps(result,indent=2)+"\n")
for r in summary:print("EARLY_GATE",r,flush=True)
if not result["passed"]:raise SystemExit(2)
