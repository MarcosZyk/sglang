"""Honest partial acceptance: correctness evidence never substitutes for noise gates."""
from pathlib import Path
import argparse,json,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("root");a=p.parse_args();root=Path(a.root)
runs=[]
for name in ("stage0_v5","stage0_v6"):
 folder=root/name;raw=[];statuses=[]
 for load in sorted(folder.glob("load*")):
  if (load/"status.json").exists():statuses.append(json.loads((load/"status.json").read_text()))
  if (load/"raw_samples.jsonl").exists():raw.extend(map(json.loads,(load/"raw_samples.jsonl").read_text().splitlines()))
 main=[r for r in raw if r["phase"]=="main"]
 windows=[d for r in main for d in r["workspace_delta"]]
 parity={}
 for r in raw:parity.setdefault(r["input_sha256"],set()).add(r["output_sha256"])
 runs.append({"run":name,"complete_loads":sum(s["complete"] for s in statuses),"completed_main_requests":len(main),
  "audited_forward_windows":len(windows),"steady_workspace_growth_zero":all(all(v==0 for v in d.values()) for d in windows),
  "pool_miss_zero":all(d["pool_misses"]==0 for d in windows),"cross_arm_tokens_identical":all(len(x)==1 for x in parity.values()),
  "publication_pass":False,"rejection":json.loads((folder/"rejected.json").read_text()),
  "aa":json.loads((folder/"paired.json").read_text())["rows"] if (folder/"paired.json").exists() else []})
numerics=json.loads((root/"numeric_prefill_all_lengths.json").read_text())
formal=[r for r in numerics["records"] if r.get("scope")=="formal main prefill"]
frozen=[r for r in numerics["records"] if r["reference"]=="frozen_paper"]
same=[r for r in numerics["records"] if r["reference"]=="S1_same_algorithm"]
result={"publication_pass":False,"status":"Formal EXP-1 through EXP-5 latency results await a physically isolated host and a passing three-load Stage0.",
 "runs":runs,"numerical_prefill":{"lengths":[1024,2048,4096,8192,16384,32768],
 "frozen_bitwise_pass":all(all(e["bitwise"] for e in r["errors"]) for r in frozen),
 "same_algorithm_bitwise_pass":all(all(e["bitwise"] for e in r["errors"]) for r in same),
 "cross_algorithm_nrms_pass":all(all(e["nrms"]<.02 for e in r["errors"]) for r in formal),
 "max_output_nrms_pct":max(r["errors"][0]["nrms"]*100 for r in formal),
 "max_state_nrms_pct":max(r["errors"][2]["nrms"]*100 for r in formal)},
 "scaling_numerical_cores":[P for P in (32,48,80) if (root/f"numeric_scaling_{P}.json").exists()],
 "v7_detail_numerical":json.loads((root/"exp1_profile_validation.json").read_text()),
 "host_topology":json.loads((root/"host/topology_audit.json").read_text())}
(root/"progress_acceptance.json").write_text(json.dumps(result,indent=2)+"\n")
print("PROGRESS_ACCEPTANCE",result["numerical_prefill"],[(r["run"],r["completed_main_requests"],r["audited_forward_windows"],r["pool_miss_zero"]) for r in runs],flush=True)
