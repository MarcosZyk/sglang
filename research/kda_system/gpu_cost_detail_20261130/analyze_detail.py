"""Summarize observer-only V7 subphase clocks and A/A controls."""
import gzip
import json
import statistics as st
import sys
from pathlib import Path

path=Path(sys.argv[1])
files=sorted(path.glob("detail_rep*.json")) or sorted(path.glob("detail_rep*.json.gz"))
runs=[json.loads(gzip.open(p,"rt").read() if p.suffix==".gz" else p.read_text()) for p in files]
assert len(runs)==3
assert all(r["complete"] and len(r["windows"])==10 for r in runs)
assert all(all(c.values()) for r in runs for c in r["validation"].values())
assert len({json.dumps(r["binaries_sha256"],sort_keys=True) for r in runs})==1
windows=[w for r in runs for w in r["windows"]]
def med(x):
    return st.median(x)
def values(arm,fn):
    return [fn(c) for w in windows for c in w["calls"] if c["arm"]==arm]
def aa(arm):
    x=[]
    for w in windows:
        pair=[c["envelope_ms"] for c in w["calls"] if c["arm"]==arm]
        assert len(pair)==2
        x.append(100*abs(pair[0]-pair[1])/st.mean(pair))
    return x
def active_rows(call,stage):
    rows=call["subphase_s"][stage]
    return [r for r in rows if sum(r)>0]
def critical(call,stage):
    return max(active_rows(call,stage),key=sum)
names=runs[0]["detail_names"]
stage_ids=(4,5,6,7)
labels=("inter_coeff_inverse","uz_kend","state_update","readout")
print("runs",[r["rep"] for r in runs],"windows",len(windows),"bitwise",True)
for arm in ("base","detail"):
    print(arm,"envelope",med(values(arm,lambda c:c["envelope_ms"])),
          "process_cpu",med(values(arm,lambda c:c["process_cpu_ms"])),
          "minor_faults_max",max(c["minor_faults"] for w in windows for c in w["calls"] if c["arm"]==arm))
    arr=aa(arm)
    print(arm,"AA median/max",med(arr),max(arr),"<=5%",sum(x<=5 for x in arr),"/",len(arr))
for stage,index in enumerate(stage_ids):
    base=med(values("base",lambda c:c["phases_ms"][index]))
    detail=med(values("detail",lambda c:c["phases_ms"][index]))
    print("\nSTAGE",labels[stage],"base_wall_ms",round(base,4),"detail_wall_ms",round(detail,4))
    totals=values("detail",lambda c:sum(critical(c,stage))*1000)
    print("critical_worker_subphase_sum_ms",round(med(totals),4))
    for j,name in enumerate(names[stage]):
        crit=med(values("detail",lambda c:critical(c,stage)[j]*1000))
        allwork=med(values("detail",lambda c:sum(row[j] for row in active_rows(c,stage))*1000))
        print(name,"critical_ms",round(crit,4),"all_worker_ms",round(allwork,3))
print("\nper_run_medians")
for run in runs:
    for arm in ("base","detail"):
        calls=[c for w in run["windows"] for c in w["calls"] if c["arm"]==arm]
        print(run["rep"],arm,"envelope",med(c["envelope_ms"] for c in calls),
              "inter",med(c["phases_ms"][4] for c in calls),
              "recompute",med(c["phases_ms"][5] for c in calls),
              "state",med(c["phases_ms"][6] for c in calls),
              "readout",med(c["phases_ms"][7] for c in calls))

print("\nper_run_key_subphases_ms")
for run in runs:
    calls=[c for w in run["windows"] for c in w["calls"] if c["arm"]=="detail"]
    metrics={
        "inverse":lambda c:critical(c,0)[1]*1000,
        "U_Z_gemm_store":lambda c:(critical(c,1)[1]+critical(c,1)[2])*1000,
        "recompute_operands":lambda c:critical(c,1)[0]*1000,
        "Kend":lambda c:critical(c,1)[3]*1000,
        "snapshot_write":lambda c:critical(c,2)[0]*1000,
        "snapshot_read_pack":lambda c:critical(c,3)[1]*1000,
        "readout_qg_prepare":lambda c:critical(c,3)[0]*1000,
    }
    print(run["rep"],*(f"{name}={med(fn(c) for c in calls):.4f}" for name,fn in metrics.items()))
