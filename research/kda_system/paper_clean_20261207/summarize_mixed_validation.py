"""Functional serving acceptance; deliberately publishes no timing statistics."""
from pathlib import Path
import argparse,hashlib,json
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("run");p.add_argument("--output",required=True);a=p.parse_args()
root=Path(a.run);load=root/"load0";target=Path(a.output);assert not target.exists()
status=json.loads((load/"status.json").read_text())
assert status["complete"] and status["config"]["validation_only"]
assert status["config"]["cores"]==64
raw=[json.loads(x) for x in (load/"raw_samples.jsonl").read_text().splitlines()]
main=[r for r in raw if r["phase"]=="main"]
assert len(status["pairs"])==3 and len(main)==9
assert {r["job"]["length"] for r in main}=={1024,32768}
parity={}
for r in raw:
 parity.setdefault(r["input_sha256"],set()).add(r["output_sha256"])
 assert r["coverage"]=={"extend":1,"decode":0,"batch":1,"input_length":r["job"]["length"],"cached_tokens":0}
 assert r["workers"]["prefix32_domain_counts"]==[11,11,10]
 assert r["workers"]["threads"]==64 and all(c==1 for c in r["workers"]["worker_affinity_counts"])
assert all(len(v)==1 for v in parity.values())
deltas=[d for r in main for d in r["workspace_delta"]]
assert len(deltas)==9 and all(all(v==0 for v in d.values()) for d in deltas)
assert all("gpu_initialized_bytes" in d and d["gpu_initialized_bytes"]==0 for d in deltas)
storage=[]
for r in raw:
 for tensors in r.get("storage_audit",[]):
  parents={}
  for t in tensors:
   pointer=t["storage_ptr"]
   if pointer in parents:assert parents[pointer]==t["storage_bytes"]
   parents[pointer]=t["storage_bytes"]
  storage.append({"T":r["job"]["length"],"variant":r["variant"],"sample":r["sample"],"tensors":tensors,
   "logical_bytes":sum(t["logical_bytes"] for t in tensors),"unique_storage_bytes":sum(parents.values()),
   "unique_storages":len(parents)})
assert {r["T"] for r in storage}=={1024,32768}
for T in (1024,32768):
 rows=[r for r in storage if r["T"]==T]
 assert len({(r["logical_bytes"],r["unique_storage_bytes"],r["unique_storages"]) for r in rows})==1
result={"complete":True,"validation_only":True,"publication_pass":False,
 "scope":"Full-model mixed-length functional audit. Timing values in retained raw rows are excluded from acceptance and the report.",
 "main_requests":len(main),"audited_forward_windows":len(deltas),"steady_workspace_growth_zero":True,
 "gpu_newly_initialized_bytes":0,"pool_miss_zero":True,"cross_arm_tokens_identical":True,
 "cores":64,"lengths":[1024,32768],"contrasts":[j["contrast"] for j in status["config"]["jobs"]],
 "raw_input_storage":storage,"native_receipt":status["native_receipt"],
 "status_sha256":hashlib.sha256((load/"status.json").read_bytes()).hexdigest(),
 "raw_samples_sha256":hashlib.sha256((load/"raw_samples.jsonl").read_bytes()).hexdigest()}
target.write_text(json.dumps(result,indent=2)+"\n")
print("MIXED_LENGTH_FUNCTIONAL_PASS",result["main_requests"],result["audited_forward_windows"],
      [(T,next(r["logical_bytes"] for r in storage if r["T"]==T),next(r["unique_storage_bytes"] for r in storage if r["T"]==T)) for T in (1024,32768)],flush=True)
