"""Trigger the conditional thread-cap diagnosis only after three-block scaling."""
from pathlib import Path
import json
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
BASE=Path("/workspace/reports/kda_system/priority_checks_20261207")
data=json.loads((BASE/"scaling_summary/paired.json").read_text());assert data["publication_accepted"]
rows=[r for r in data["scaling"] if r["batch"]==1 and r["variant"]=="FuseRow1" and r["metric"]=="decode_operator_ms" and r["cores"]>32]
assert {r["cores"] for r in rows}=={48,64,80}
selected=[r["cores"] for r in rows if r["vs32_gm"]<.98 and all(v<1 for v in r["block_ratios"])]
result={"complete":True,"triggered":bool(selected),"selected_cores":selected,"basis":rows,
 "rule":"B1 FuseRow1 vs32 geometric mean <0.98 and all three block ratios <1. A/A remains descriptive; no samples removed.",
 "scope":"Targeted default-FuseRow1/Capped same-process A/C/A at each affected core budget, three loads, B1/B4 control. Does not replace the main four-budget scaling matrix."}
(HERE/"evidence/capped_plan.json").write_text(json.dumps(result,indent=2)+"\n")
print(" ".join(map(str,selected)))
