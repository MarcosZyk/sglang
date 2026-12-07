"""Deterministic routing and actual input storage; excludes all warmup timings."""
from pathlib import Path
import argparse,json,statistics
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("folder");p.add_argument("--output",required=True);a=p.parse_args()
folder=Path(a.folder);s=json.loads((folder/"status.json").read_text());assert s["complete"]
raw=list(map(json.loads,(folder/"raw_samples.jsonl").read_text().splitlines()))
assert all(r["phase"]=="warmup" for r in raw) and len(raw)==24
parity={}
for r in raw:parity.setdefault(r["input_sha256"],set()).add(r["output_sha256"])
assert all(len(v)==1 for v in parity.values())
frames=list(map(json.loads,(folder/"layer_trace.jsonl").read_text().splitlines()))
routing=[]
for B in (1,2,4,8,16):
 selected=[r for r in frames if r["mode"]=="DECODE" and r["batch_size"]==B and r["control"].get("detail",False)]
 assert len(selected)==126
 assert all("routing" in r and r["routing"]["shape"]==[B,8] for r in selected)
 counts=[len(r["routing"]["expert_union"]) for r in selected]
 distinct=[len({tuple(x) for x in r["routing"]["per_token_experts"]}) for r in selected]
 routing.append({"batch":B,"decode_frames":len(counts),"routed_expert_union_mean":statistics.mean(counts),
  "routed_expert_union_median":statistics.median(counts),"routed_expert_union_min":min(counts),"routed_expert_union_max":max(counts),
  "all_requests_same_route_frames":sum(x==1 for x in distinct)})
 if B>1:assert statistics.median(counts)>8,("collapsed MoE routes",B,counts)
prefill=[r for r in frames if r["mode"]=="EXTEND" and r["tokens"]==8192 and r["control"].get("detail",False)]
assert len(prefill)==2
meta=[r for r in prefill[0]["input_tensors"] if r["name"] in ("mixed_qkv","raw_gate","raw_beta","raw_norm_gate")]
assert len(meta)==4
storages={r["storage_ptr"]:r["storage_bytes"] for r in meta}
actual={"T":8192,"tensors":meta,"logical_bytes":sum(r["logical_bytes"] for r in meta),
 "unique_storage_bytes":sum(storages.values()),"unique_storages":len(storages),
 "scaled_32k_logical_bytes":4*sum(r["logical_bytes"] for r in meta),
 "scaled_32k_storage_bytes":4*sum(storages.values()),
 "scope":"Actual 8K serving tensor storage metadata. 32K values scale the token dimension; they are not a separate 32K storage observation. Excludes convolution output, activated prefix and other workspaces."}
result={"complete":True,"validation_only":True,"token_parity":True,"routing":routing,"raw_activations":actual,
 "scope":"One diagnostic model load, two identical warm requests per arm. Per-step routed expert union at layer1 excludes the always-active shared expert. No latency or instrument-overhead claim."}
Path(a.output).write_text(json.dumps(result,indent=2)+"\n")
print("ROUTING_STORAGE_VALIDATED",routing,{k:v for k,v in actual.items() if k!="tensors"},flush=True)
