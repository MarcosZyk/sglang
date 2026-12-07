"""Per-pair model Amdahl accounting from complete, unfiltered serving samples."""
from pathlib import Path
import argparse,csv,json,math,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("root");p.add_argument("--final",required=True);a=p.parse_args()
root=Path(a.root);records=[]
for folder in sorted(root.glob("load*")):
 status=json.loads((folder/"status.json").read_text());assert status["complete"]
 raw={r["sample"]:r for r in map(json.loads,(folder/"raw_samples.jsonl").read_text().splitlines())}
 for pair in status["pairs"]:
  if [r["variant"] for r in pair["arms"]]!=["G",a.final,"G"]:continue
  arms=[[raw[k] for k in arm["samples"]] for arm in pair["arms"]]
  if arms[0][0]["job"]["kind"]!="prefill":continue
  metrics=[{name:statistics.median(r["metrics"][name] for r in arm) for name in arm[0]["metrics"]} for arm in arms]
  base={k:.5*(metrics[0][k]+metrics[2][k]) for k in metrics[0]};candidate=metrics[1]
  m0,m1=base["model_forward_ms"],candidate["model_forward_ms"]
  o0,o1=base["all_kda_operator_ms"],candidate["all_kda_operator_ms"]
  records.append({"case":pair["case"],"load":status["load"],"round":pair["round"],"length":arms[0][0]["job"]["length"],
    "baseline_model_ms":m0,"candidate_model_ms":m1,"baseline_all_kda_ms":o0,"candidate_all_kda_ms":o1,
    "baseline_kda_fraction_pct":100*o0/m0,"operator_saved_ms":o0-o1,"model_saved_ms":m0-m1,
    "other_modules_saved_ms":(m0-m1)-(o0-o1),"amdahl_x":m0/(m0-o0+o1),"observed_model_x":m0/m1})
summary=[]
for L in sorted({r["length"] for r in records}):
 rows=[r for r in records if r["length"]==L];assert len(rows)==15
 per_load=[]
 for load in range(3):
  selected=[r for r in rows if r["load"]==load];assert len(selected)==5
  per_load.append({k:statistics.median(r[k] for r in selected) for k in selected[0] if k not in ("case","load","round","length")})
 combined={"length":L}
 for k in per_load[0]:
  values=[r[k] for r in per_load]
  combined[k]=math.exp(statistics.mean(map(math.log,values))) if k.endswith("_x") else statistics.median(values)
  if k.endswith("_x"):combined[k+"_min"]=min(values);combined[k+"_max"]=max(values)
 summary.append(combined)
(root/"model_components.json").write_text(json.dumps({"complete":True,"pairs":records,"summary":summary,
 "scope":"Direct G/Final/G arm medians; model = 20 real KDA operators + all remaining modules. Positive other_modules_saved_ms means remaining modules ran faster.",
 "formula":"Within load, median of five per-pair quantities; across three loads median ms/fractions and GM ratios."},indent=2)+"\n")
with (root/"model_components.csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print("MODEL_ACCOUNTING_COMPLETE",len(summary),flush=True)
