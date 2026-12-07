"""Summarize diagnostic counter brackets without claiming DRAM bandwidth."""
from pathlib import Path
import csv,json,statistics
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
BASE=Path("/workspace/reports/kda_system/priority_checks_20261207")
profile=json.loads((BASE/"prefill_profile_v1/profile.json").read_text())
rows=[]
for r in profile["rows"]:
 b=r.get("pmu_bracket")
 if not b:continue
 active={w["cpu"] for w in r["worker_ms"] if w["consume_chunks"]>0}
 ds=[d for d in b["deltas"] if d["cpu"] in active]
 assert len(ds)==len(active) and all(d["time_running_ns"]>0 for d in ds)
 wall=b["native_end_ns"]-b["native_start_ns"]
 vals={k:sum(d[k]*d["time_enabled_ns"]/d["time_running_ns"] for d in ds)
  for k in ("cycles","instructions","cache_references","cache_misses")}
 mperf=sum(d["mperf"] for d in ds);assert mperf>0
 rows.append({"length":r["length"],"variant":r["variant"],"rep":r["rep"],"active_workers":len(active),
  "native_ms":wall/1e6,**vals,
  "cache_misses_per_token":vals["cache_misses"]/r["length"],
  "instructions_per_token":vals["instructions"]/r["length"],
  "active_aperf_mperf_ratio":sum(d["aperf"] for d in ds)/mperf,
  "minimum_time_running_fraction":min(d["time_running_ns"]/d["time_enabled_ns"] for d in ds),
  "mean_counter_native_interval_ratio":statistics.mean(d["counter_interval_ns"]/wall for d in ds)})
summary=[]
for L,name in sorted({(r["length"],r["variant"]) for r in rows}):
 rs=[r for r in rows if (r["length"],r["variant"])==(L,name)]
 summary.append({"length":L,"variant":name,"samples":len(rs),
  **{k:statistics.median(r[k] for r in rs) for k in rs[0] if k not in ("length","variant","rep")}})
OUT=HERE/"evidence"
result={"complete":bool(rows),"diagnostic_only":True,"rows":rows,"summary":summary,
 "scope":"Standalone uninstrumented replay counter brackets. Active computational workers only; idle workers excluded by actual consume counts.",
 "limits":"Counter brackets include RPC/read overhang and ACTIVE spin. Generic perf cache_misses are cache-event counts, not DRAM bytes or bandwidth. Frequency is hardware APERF/MPERF ratio; it does not identify the reason for a frequency change. Counts scaled by each interval's time_enabled/time_running; fractions retained."}
(OUT/"prefill_pmu.json").write_text(json.dumps(result,indent=2)+"\n")
if summary:
 with (OUT/"prefill_pmu.csv").open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print("PRIORITY_PMU_SUMMARY_COMPLETE",len(rows),len(summary),flush=True)
