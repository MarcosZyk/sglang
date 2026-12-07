"""Summarize the separate ordinary scratch-lifetime diagnostic."""
from capacity_common import *
P=O/"scratch";target=O/"SCRATCH_SUMMARY.json";assert not target.exists()
plan=json.loads((P/"plan.json").read_text());assert json.loads((P/"ENVIRONMENT_RESTORED.json").read_text())["complete"]
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
workers=[json.loads(f.read_text()) for f in sorted(P.glob("worker_*.json"))]
assert len(workers)==3 and all(w["complete"] for w in workers)
results=[]
for case in plan["parameters"]:
    rows=[next(r for r in w["rows"] if r["case"]==case) for w in workers]
    assert all(r["bitwise_verified"] for r in rows)
    arms={arm:{"median_ms":statistics.median(r["variants"][arm]["median_ms"] for r in rows),
               "process_ms":[r["variants"][arm]["median_ms"] for r in rows],
               "median_minor_faults":statistics.median(r["variants"][arm]["median_minor_faults"] for r in rows),
               "process_minor_faults":[r["variants"][arm]["median_minor_faults"] for r in rows]} for arm in ["original","reused","anchor","amx"]}
    ratios=[r["original_to_reused"] for r in rows]
    results.append({"case":case,"arms":arms,"original_to_reused":{"median":statistics.median(ratios),"geomean":math.exp(statistics.mean(math.log(x) for x in ratios)),"min":min(ratios),"max":max(ratios),"process_values":ratios},
                    "reused_over_anchor":{"process_values":[r["variants"]["reused"]["median_ms"]/r["variants"]["anchor"]["median_ms"] for r in rows]}})
files=[P/"plan.json",P/"ENVIRONMENT_RESTORED.json",*sorted(P.glob("worker_*.json")),S/"summarize_scratch.py"]
record={"complete":True,"diagnostic_only":True,"utc":utc(),"results":results,"bitwise_source_copy_checks":sum(len(w["checks"])+len(w["rows"]) for w in workers),
        "scope":"Three fresh processes; matched allocation-lifetime diagnostic, not the A/A-gated publication comparison. Reuse only L/M allocations, with unchanged per-chunk zeroing, inverse algorithm, strides, packing, and math.",
        "inference":"Removing repeated large L/M allocation substantially reduces long-C3424 faults and latency. C656 still loses to C64 without a repeated inverse-allocation fault cost; large-chunk failure is not solely an allocator issue.",
        "hashes":{str(f.relative_to(R)):sha(f) for f in files}}
write(target,record)
for r in results:print("SCRATCH SUMMARY",r["case"],{k:(round(v["median_ms"],4),v["median_minor_faults"]) for k,v in r["arms"].items()},"gain",r["original_to_reused"],flush=True)
