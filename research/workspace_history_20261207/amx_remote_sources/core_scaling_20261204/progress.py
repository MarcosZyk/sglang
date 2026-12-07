"""Read-only campaign progress. Docker only."""
from pathlib import Path
import json
assert Path("/.dockerenv").exists()
D=Path("/workspace/reports/kda_system/core_scaling_20261204")
r=[json.loads(p.read_text()) for p in (D/"serving").glob("*_c*/status.json")]
main=[x for x in r if not x["pilot"]]
pilot=[x for x in r if x["pilot"]]
out={"pilot_complete":sum(x["complete"] for x in pilot),"main_loads_complete":sum(x["complete"] for x in main),
 "main_requests_sampled":sum(len(x["rows"]) for x in main),"target_main_requests":216,
 "active":[{"cores":x["cores"],"seed":x["seed"],"pilot":x["pilot"],"sampled":len(x["rows"]),"error":x.get("error")} for x in r if not x["complete"]]}
print(json.dumps(out),flush=True)
