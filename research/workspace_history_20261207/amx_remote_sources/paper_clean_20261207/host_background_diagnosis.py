"""Summarize measured host mpstat; online siblings alone do not prove contention."""
from pathlib import Path
import datetime,hashlib,json,statistics
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace/reports/kda_system/paper_clean_20261207")
host=ROOT/"host"
domains=[range(8,40),range(48,80),range(88,120)]
compute=[domains[i%3][i//3] for i in range(64)]
allocated=set().union(*map(set,domains))
groups={"compute_smt_siblings":{c+120 for c in compute},
        "outside_container":set(range(240))-allocated}
def percentile(values,q):
 values=sorted(values);return values[min(len(values)-1,int((len(values)-1)*q))]
files=[]
for path in sorted(host.glob("*.txt.mpstat")):
 frames={};columns=None
 for line in path.read_text().splitlines():
  fields=line.split()
  if "CPU" in fields and "%idle" in fields:
   columns=fields[fields.index("CPU"):];continue
  if not columns or len(fields)<len(columns)+1:continue
  prefix=fields[:-len(columns)]
  if any(x.lower().startswith(("average","平均")) for x in prefix):continue
  row=dict(zip(columns,fields[-len(columns):]))
  if not row["CPU"].isdigit():continue
  frames.setdefault(" ".join(prefix),{})[int(row["CPU"])]=100-float(row["%idle"])
 if not frames:continue
 summaries={}
 for name,cpus in groups.items():
  values=[busy for frame in frames.values() for cpu,busy in frame.items() if cpu in cpus]
  totals=[sum(frame.get(cpu,0) for cpu in cpus)/100 for frame in frames.values()]
  if values:summaries[name]={"logical_cpus":len(cpus),"mean_busy_pct":statistics.mean(values),
    "p95_busy_pct":percentile(values,.95),"peak_cpu_interval_busy_pct":max(values),
    "mean_equivalent_busy_cpus":statistics.mean(totals),"peak_equivalent_busy_cpus":max(totals)}
 files.append({"file":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
   "intervals":len(frames),"groups":summaries})
runs=[]
for run in ("stage0_v5","stage0_v6"):
 for load in sorted((ROOT/run).glob("load*")):
  status=json.loads((load/"status.json").read_text())
  start=datetime.datetime.fromtimestamp(status["started_unix"],datetime.timezone.utc)
  candidates=[f for f in files if datetime.datetime.strptime(Path(f["file"]).name.split(".")[0],"%Y%m%dT%H%M%SZ").replace(tzinfo=datetime.timezone.utc)<=start]
  latest=max(candidates,key=lambda f:f["file"]) if candidates else None
  runs.append({"run":run,"load":status["load"],"started_utc":start.isoformat(),"closest_preceding_host_monitor":latest})
result={"complete":True,"publication_pass":False,"host_idle_verified":False,
 "scope":"Measured 10-second mpstat intervals, outside the container and on the 64 compute cores' SMT siblings. 100-%idle includes scheduler/kernel/IRQ/iowait activity; not attributed to a specific process or individual timed request.",
 "limitations":"Process ps %CPU is lifetime averaged and is not used as instantaneous load. Online SMT siblings prove shared execution resources, not that each sibling is busy throughout a request. CPU utilization does not measure DDR5/LLC traffic.",
 "runs":runs,"all_monitors":files}
(host/"background_diagnosis.json").write_text(json.dumps(result,indent=2)+"\n")
print("HOST_BACKGROUND_DIAGNOSIS",[(r["run"],r["load"],r["closest_preceding_host_monitor"]["groups"] if r["closest_preceding_host_monitor"] else None) for r in runs],flush=True)
