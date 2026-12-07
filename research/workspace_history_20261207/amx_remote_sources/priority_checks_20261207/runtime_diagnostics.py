"""Pinned direct A/C/A runtime controls; no arithmetic performance claims."""
from pathlib import Path
import argparse,ctypes,csv,json,os,random,statistics,time,hashlib
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument("--cores",type=int,choices=(32,48,64,80),required=True)
p.add_argument("--out",required=True);a=p.parse_args()
from isolation_watch import require_live
isolation_folder=Path(a.out).parent/"isolation"
require_live(isolation_folder)
P=a.cores;ds=[range(8,40),range(48,80),range(88,120)]
cpus=[ds[i%3][i//3] for i in range(P)]
os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS=str(P),OMP_THREAD_LIMIT=str(P),OMP_PROC_BIND="true",
 OMP_PLACES=",".join("{"+str(c)+"}" for c in cpus),OMP_WAIT_POLICY="ACTIVE",MKL_NUM_THREADS=str(P))
ctypes.CDLL("libnuma.so.1")
import torch,sgl_kernel
torch.set_num_threads(P);torch.set_num_interop_threads(1)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
bind=ctypes.CDLL("/workspace/.cache/torch_extensions/kda_paper_clean_20261207/affinity.so")
assert bind.bind_ordered((ctypes.c_int*P)(*cpus),P)==0
torch.ops.load_library("/workspace/.cache/torch_extensions/kda_runtime_diag_20261207/kda_runtime_diag_20261207.so")
op=torch.ops.kda_runtime_diag_20261207
def check_workers(team):
 values=op.workers(team);actual=values[::2]
 assert actual==cpus[:team] and values[1::2]==[1]*team,(team,values,cpus)
 return actual
probes={str(n):check_workers(n) for n in sorted({P,32})}
rows=[];raw=[]
def sample(tasks,mode,team):
 require_live(isolation_folder)
 reps=500 if mode==0 else 200
 begin=time.perf_counter_ns();elapsed,checksum=op.measure(P,team,tasks,reps,mode);end=time.perf_counter_ns()
 require_live(isolation_folder)
 expected=0 if mode==0 else reps*(tasks+(P if mode==2 else 0))
 assert elapsed>0 and checksum==expected,(elapsed,checksum,expected)
 return {"team":team,"us":elapsed,"checksum":checksum,"reps":reps,"begin_perf_ns":begin,"end_perf_ns":end}
schedule=[(tasks,mode,rep) for tasks in (32,128) for mode in (0,1,2) for rep in range(5)]
random.Random(20261207+P).shuffle(schedule)
for tasks,mode in {(t,m) for t,m,_ in schedule}:
 for team in (P,min(P,tasks)):
  for _ in range(3):sample(tasks,mode,team)
for tasks,mode,rep in schedule:
 medians=[]
 for arm,team in (("A1",P),("C",min(P,tasks)),("A2",P)):
  samples=[sample(tasks,mode,team) for _ in range(3)]
  raw.extend({"cores":P,"tasks":tasks,"mode":mode,"pair":rep,"arm":arm,**s} for s in samples)
  medians.append(statistics.median(s["us"] for s in samples))
 b,c,e=medians
 rows.append({"cores":P,"tasks":tasks,"mode":mode,"pair":rep,"A1_us":b,"C_us":c,"A2_us":e,
  "paired_ratio":(b+e)/2/c,"aa_pct":100*abs(b-e)/((b+e)/2)})
for team in sorted({P,32}):assert check_workers(team)==probes[str(team)]
summary=[]
for tasks,mode in sorted({(r["tasks"],r["mode"]) for r in rows}):
 rs=[r for r in rows if (r["tasks"],r["mode"])==(tasks,mode)]
 summary.append({"cores":P,"tasks":tasks,"mode":mode,"default_team":P,"capped_team":min(P,tasks),
  "default_us":statistics.median((r["A1_us"]+r["A2_us"])/2 for r in rs),
  "capped_us":statistics.median(r["C_us"] for r in rs),
  "paired_median":statistics.median(r["paired_ratio"] for r in rs),
  "median_aa_pct":statistics.median(r["aa_pct"] for r in rs),"max_aa_pct":max(r["aa_pct"] for r in rs)})
result={"complete":True,"diagnostic_only":True,"publication_accepted":False,"cores":P,
 "workers":probes,"rows":rows,"raw_samples":raw,"summary":summary,
 "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "build_receipt":json.loads((HERE/"runtime_diag_build_receipt.json").read_text()),
 "mode_definitions":{"0":"Amortized persistent-team explicit barrier; one fork/join also divided by 500.",
 "1":"Repeated minimal static parallel-for, padded one-store tasks; fork/join and workshare included.",
 "2":"Same minimal parallel-for, with full P-team pulse before EVERY region outside its timer; captures team resizing."},
 "protocol":"5 A/C/A pairs, 3 repeated-call samples per arm; native loop means in microseconds, arm/pair medians.",
 "limits":"No AMX/AVX recurrence. Runtime controls cannot assign all actual kernel savings to barriers; mode2 sample bracket contains untimed full-team pulses. Runtime warm state and frequency differ from model serving."}
out=Path(a.out);out.write_text(json.dumps(result,indent=2)+"\n")
with out.with_suffix(".csv").open("w",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
print("PRIORITY_RUNTIME_DIAG_COMPLETE",P,summary,flush=True)
