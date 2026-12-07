"""Read-only APERF/MPERF sampling from the privileged isolation helper."""
from pathlib import Path
import argparse,json,os,struct,time
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--cores",type=int,required=True)
p.add_argument("--interval",type=float,default=1);a=p.parse_args()
root=Path(a.out);stop=root/"MSR_STOP";status=root/"msr_status.json"
domains=[range(8,40),range(48,80),range(88,120)];cpus=[domains[i%3][i//3] for i in range(a.cores)]
assert not status.exists()
fds={};previous={};records=0;errors=[]
def write_status(complete):
 status.write_text(json.dumps({"complete":complete,"samples":records,"errors":errors,"cores":cpus,
  "interval_seconds":a.interval,"scope":"Read-only hardware APERF/MPERF deltas while not halted. Ratio is effective frequency relative to reference; not a thermal event counter or a DRAM bandwidth measurement."},indent=2)+"\n")
try:
 for c in cpus:fds[c]=os.open(f"/dev/cpu/{c}/msr",os.O_RDONLY)
 write_status(False)
 with (root/"msr_samples.jsonl").open("x",buffering=1) as output:
  deadline=time.monotonic()
  while not stop.exists():
   start=time.perf_counter_ns();values=[]
   for c,fd in fds.items():
    now=(struct.unpack("<Q",os.pread(fd,8,0xe8))[0],struct.unpack("<Q",os.pread(fd,8,0xe7))[0])
    if c in previous:
     da,dm=[(v-w)&((1<<64)-1) for v,w in zip(now,previous[c])]
     values.append({"cpu":c,"aperf_delta":da,"mperf_delta":dm,"aperf_mperf_ratio":da/dm if dm else None})
    previous[c]=now
   end=time.perf_counter_ns()
   output.write(json.dumps({"start_perf_ns":start,"end_perf_ns":end,"unix":time.time(),"values":values},separators=(",",":"))+"\n")
   records+=1;deadline+=a.interval
   # Short checks make cleanup independent of the interval.
   while not stop.exists() and time.monotonic()<deadline:time.sleep(min(.05,max(0,deadline-time.monotonic())))
except BaseException as e:
 errors.append(repr(e))
finally:
 for fd in fds.values():os.close(fd)
 write_status(True)
print("PRIORITY_MSR_SAMPLER_COMPLETE",records,errors,flush=True)
