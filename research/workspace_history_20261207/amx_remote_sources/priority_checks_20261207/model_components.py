"""Same-pair operator/model Amdahl accounting; no cross-contrast multiplication."""
from pathlib import Path
import argparse,json,math,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("root");a=p.parse_args()
root=Path(a.root);d=json.loads((root/"paired.json").read_text());assert d["collection_complete"]
keys={};rows=[]
for r in d["pairs"]:keys.setdefault((r["case"],r["load"],r["round"]),{})[r["metric"]]=r
for (case,load,rep),metrics in sorted(keys.items()):
 if not {"model_forward_ms","all_kda_operator_ms"}<=metrics.keys():continue
 model=metrics["model_forward_ms"];op=metrics["all_kda_operator_ms"]
 mb=(model["A1_ms"]+model["A2_ms"])/2;mc=model["C_ms"];ob=(op["A1_ms"]+op["A2_ms"])/2;oc=op["C_ms"]
 assert mb>ob and mc>oc and mb-(ob-oc)>0
 rows.append({"case":case,"load":load,"round":rep,"baseline_model_ms":mb,"candidate_model_ms":mc,
  "baseline_20kda_operator_ms":ob,"candidate_20kda_operator_ms":oc,"baseline_operator_share_pct":100*ob/mb,
  "operator_saved_ms":ob-oc,"model_saved_ms":mb-mc,"other_modules_delta_ms":(mb-mc)-(ob-oc),
  "amdahl_predicted_model_ratio":mb/(mb-(ob-oc)),"observed_model_ratio":mb/mc})
summary=[]
for case in sorted({r["case"] for r in rows}):
 per=[]
 for load in range(3):
  rs=[r for r in rows if (r["case"],r["load"])==(case,load)];assert rs
  per.append({"load":load,**{k:statistics.median(r[k] for r in rs) for k in rs[0] if k not in ("case","load","round")}})
 entry={"case":case,"per_load":per}
 for k in per[0]:
  if k=="load":continue
  entry[k]=math.exp(statistics.mean(math.log(r[k]) for r in per)) if k.endswith("_ratio") else statistics.median(r[k] for r in per)
 summary.append(entry)
out={"complete":True,"scope":"Inclusive 20-layer KDA backend operators and same-pair model_forward. Rest of model is assumed fixed only for the prediction; measured residual is reported.",
 "method":"Join the exact same case/load/round arm medians before any accounting; per-load pair median, then 3-load GM for ratios and median for absolute components.",
 "pairs":rows,"summary":summary}
(root/"model_components.json").write_text(json.dumps(out,indent=2)+"\n")
print("PRIORITY_MODEL_COMPONENTS_COMPLETE",len(rows),flush=True)
