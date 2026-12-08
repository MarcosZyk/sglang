"""Temporary host CPU isolation with durable snapshots and automatic restoration.
Runs only in a privileged Docker helper with the host PID namespace.
"""
from pathlib import Path
import argparse,datetime,errno,http.client,json,os,signal,socket,time,traceback
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--plan",action="store_true")
p.add_argument("--wrapper-pid",type=int);p.add_argument("--max-seconds",type=int,default=7200)
p.add_argument("--bench-name",default="amx-a3b-bench-isolated");p.add_argument("--cores",type=int,choices=(32,48,64,80),default=64)
p.add_argument("--worker-order",choices=("clustered","interleaved"),default="clustered");a=p.parse_args()
OUT=Path(a.out);OUT.mkdir(parents=True,exist_ok=True);os.chown(OUT,1458538,495)
PROC=Path("/hostproc");CG=Path("/hostcgroup/cpuset");IRQ=Path("/hostirq")
# This host's runtime retains a private cgroup namespace despite the Docker
# flag. Join PID1's cgroup namespace inside this helper before resolving paths.
assert os.geteuid()==0,"Isolation helper needs --user=0:0"
fd=os.open(PROC/"1/ns/cgroup",os.O_RDONLY)
try:os.setns(fd,0)
finally:os.close(fd)
from cpu_plan import plan as cpu_plan
PLACEMENT=cpu_plan(a.cores,a.worker_order)
WORKER_CPUS=PLACEMENT["worker_cpus"]
RES=set(WORKER_CPUS+PLACEMENT["support_cpus"])
RES|={c+120 for c in tuple(RES)}
HK=set()
for item in PLACEMENT["housekeeping"].split(","):
 bounds=list(map(int,item.split("-")));HK.update(range(bounds[0],bounds[-1]+1))
def expand(s):
 result=set()
 for part in s.strip().split(","):
  if not part:continue
  bounds=list(map(int,part.split("-")));result.update(range(bounds[0],bounds[-1]+1))
 return result
def compact(cpus):
 result=[];values=sorted(cpus);lo=hi=None
 for c in values:
  if lo is None:lo=hi=c
  elif c==hi+1:hi=c
  else:result.append(str(lo) if lo==hi else f"{lo}-{hi}");lo=hi=c
 if lo is not None:result.append(str(lo) if lo==hi else f"{lo}-{hi}")
 return ",".join(result)
def write(name,data):
 path=OUT/name;tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(data,indent=2)+"\n");os.replace(tmp,path)
def event(kind,**data):
 with (OUT/"events.jsonl").open("a") as f:f.write(json.dumps({"unix":time.time(),"event":kind,**data},separators=(",",":"))+"\n")
class Docker(http.client.HTTPConnection):
 def __init__(self):super().__init__("localhost",timeout=30)
 def connect(self):
  self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.settimeout(self.timeout);self.sock.connect("/docker.sock")
def api(method,path,body=None):
 c=Docker();payload=None if body is None else json.dumps(body)
 c.request(method,"/v1.41"+path,body=payload,headers={"Content-Type":"application/json"})
 response=c.getresponse();raw=response.read();c.close()
 if response.status>=300:raise RuntimeError((method,path,response.status,raw.decode(errors="replace")))
 return json.loads(raw) if raw else None
def info(tid):
 text=(PROC/str(tid)/"stat").read_text();rest=text[text.rfind(")")+2:].split()
 return {"tid":tid,"start":int(rest[19]),"comm":text[text.find("(")+1:text.rfind(")")],
         "flags":int(rest[6]),"kernel":bool(int(rest[6])&0x00200000),"state":rest[0]}
def group(tid):
 for line in (PROC/str(tid)/"cgroup").read_text().splitlines():
  _,controllers,path=line.split(":",2)
  if "cpuset" in controllers.split(","):return path.strip("/")
 raise RuntimeError(("cpuset group absent",tid))
def tids():
 for pid in PROC.iterdir():
  if not pid.name.isdigit():continue
  try:
   for task in (pid/"task").iterdir():yield int(task.name)
  except (FileNotFoundError,ProcessLookupError,PermissionError):continue
BENCH=api("GET",f"/containers/{a.bench_name}/json")
OTHERS={n:api("GET",f"/containers/{n}/json") for n in ("amx-a3b-bench","amx-explore") if n!=a.bench_name}
bench_group=group(BENCH["State"]["Pid"]);helper_group=group(os.getpid())
assert bench_group and helper_group and ".." not in bench_group.split("/") and ".." not in helper_group.split("/"),"Helper requires --cgroupns=host"
def exempt(path):return path==bench_group or path.startswith(bench_group+"/") or path==helper_group or path.startswith(helper_group+"/")
def ancestor(path,target):return not path or target.startswith(path+"/")
def protected_group(path):return exempt(path) or ancestor(path,bench_group)
bench_parent=bench_group.rsplit("/",1)[0]
assert bench_parent=="amxexperiment.slice","Experiment must use a separate root cgroup branch"
snapshot={"started_unix":time.time(),"allocated_compute_cores":a.cores,"cpu_plan":PLACEMENT,"worker_cpu_order":WORKER_CPUS,"reserve":compact(RES),"housekeeping":compact(HK),"bench_group":bench_group,
 "helper_group":helper_group,"irq_changed":[],"containers":{n:{"id":v["Id"],"cpuset":v["HostConfig"]["CpusetCpus"],"paused":v["State"]["Paused"],"image":v["Image"],"init":v["HostConfig"].get("Init",False)}
 for n,v in {a.bench_name:BENCH,**OTHERS}.items()},"groups":{},"threads":{},"irqs":{},"irqbalance_stopped":[],
 "exempt_thread_provenance":{},"nonrunnable_userspace":{},
 "experiment_groups":{name:{"cpus":(CG/name/"cpuset.cpus").read_text().strip(),
 "exclusive":(CG/name/"cpuset.cpu_exclusive").read_text().strip()} for name in (bench_parent,bench_group)}}
def capture_groups():
 changed=False
 for path in CG.rglob("cpuset.cpus"):
  name=str(path.parent.relative_to(CG))
  if name==".":name=""
  if protected_group(name) or name in snapshot["groups"]:continue
  try:
   cpu=path.read_text().strip();exclusive=(path.parent/"cpuset.cpu_exclusive").read_text().strip()
  except FileNotFoundError:continue
  if exclusive!="0":raise RuntimeError(("outside exclusive cpuset needs separate allocation",name,cpu))
  snapshot["groups"][name]={"cpus":cpu,"exclusive":exclusive};changed=True
 return changed
def capture_threads():
 changed=False
 for tid in tids():
  try:
   r=info(tid);path=group(tid)
   if exempt(path):changed=exit_guard.observe(r,path) or changed;continue
   if not r["kernel"] and exit_guard.nonrunnable(r):
    key=exit_guard.key(r)
    if key not in snapshot["nonrunnable_userspace"]:
     snapshot["nonrunnable_userspace"][key]={**r,"group":path};changed=True
    continue
   if exit_guard.verify(r,path):continue
   key=f"{tid}:{r['start']}"
   if key in snapshot["threads"]:continue
   r.update(group=path,affinity=sorted(os.sched_getaffinity(tid)),original_affinity_observed=True)
   if globals().get("session_active",False):
    # A new thread may have inherited the temporary housekeeping mask.
    # Release that inherited restriction using its pre-existing leader or
    # closest pre-session cgroup allowance; do not call it an observed original.
    tgid=int(next(s.split()[1] for s in (PROC/str(tid)/"status").read_text().splitlines() if s.startswith("Tgid:")))
    allowance=initial_affinity_by_tid.get(tgid)
    parent=path
    while allowance is None:
     if parent in initial_group_names:allowance=expand(snapshot["groups"][parent]["cpus"]);break
     if protected_group(parent):allowance=expand((CG/parent/"cpuset.cpus").read_text());break
     parent=parent.rsplit("/",1)[0] if "/" in parent else ""
    r.update(restore_affinity=sorted(allowance),original_affinity_observed=False)
   snapshot["threads"][key]=r;changed=True
  except (FileNotFoundError,ProcessLookupError):continue
 return changed
def snapshot_irq():
 for path in IRQ.glob("[0-9]*/smp_affinity_list"):
  try:snapshot["irqs"][str(path.relative_to(IRQ))]=path.read_text().strip()
  except (FileNotFoundError,OSError):continue
 default=IRQ/"default_smp_affinity"
 snapshot["default_irq_affinity"]=default.read_text().strip() if default.exists() else None
def set_group(name,cpus):
 path=CG/name/"cpuset.cpus"
 if path.exists():
  try:path.write_text(compact(cpus)+"\n")
  except OSError as e:raise OSError(e.errno,str(e),str(path)) from e
def constrain_groups_once():
 names=sorted(snapshot["groups"],key=lambda n:len(n.split("/")))
 targets={}
 for name in names:
  original=expand(snapshot["groups"][name]["cpus"])
  parent=name.rsplit("/",1)[0] if "/" in name else ""
  allowed=targets.get(parent)
  if allowed is None:
   allowed=expand((CG/parent/"cpuset.cpus").read_text())
  desired=(original&HK&allowed) or (allowed&HK if original else set())
  assert desired or not original,("No housekeeping CPU inside parent",name)
  targets[name]=desired
 # Expand ancestors first, then restrict descendants before parents.
 for name in names:
  path=CG/name/"cpuset.cpus"
  if path.exists():
   current=expand(path.read_text())
   if targets[name]-current:set_group(name,current|targets[name])
 for name in reversed(names):
  path=CG/name/"cpuset.cpus"
  if path.exists() and expand(path.read_text())!=targets[name]:set_group(name,targets[name])
def constrain_groups():
 # New cgroups may appear between inventory and descendant-first restriction.
 # Retry only preparation, before any performance sample or readiness.
 for attempt in range(3):
  try:return constrain_groups_once()
  except OSError as e:
   if e.errno!=errno.EBUSY or attempt==2:raise
   event("cpuset_busy_inventory_refresh",attempt=attempt,path=e.filename)
   capture_groups();capture_threads();write("snapshot.json",snapshot)
def constrain_threads():
 failures=[]
 for r in snapshot["threads"].values():
  try:
   current=info(r["tid"])
   if current["start"]!=r["start"]:continue
   current_group=group(r["tid"])
   if exempt(current_group):exit_guard.observe(current,current_group);continue
   if not current["kernel"] and (exit_guard.nonrunnable(current) or exit_guard.verify(current,current_group)):continue
   desired=set(r["affinity"])&HK or HK
   os.sched_setaffinity(r["tid"],desired)
  except (FileNotFoundError,ProcessLookupError):continue
  except OSError as e:
   terminal=False
   try:
    current=info(r["tid"])
    if current["start"]!=r["start"]:continue
    current_group=group(r["tid"])
    if exempt(current_group):exit_guard.observe(current,current_group);continue
    if not current["kernel"] and exit_guard.verify(current,current_group):continue
    terminal=exit_guard.nonrunnable(current)
   except (FileNotFoundError,ProcessLookupError):continue
   failures.append({"tid":r["tid"],"comm":r["comm"],"kernel":r["kernel"],"errno":e.errno,"nonrunnable":terminal,
                    "current_flags":current["flags"],"current_state":current["state"],"current_group":current_group})
 nonkernel=[r for r in failures if not r["kernel"] and not r["nonrunnable"]]
 if nonkernel:raise RuntimeError(("userspace affinity could not be isolated",nonkernel))
 return failures
def constrain_irq():
 failures=[]
 for r in snapshot["threads"].values():
  if r["comm"]=="irqbalance" and not r["state"].startswith("T"):
   try:
    if info(r["tid"])["start"]==r["start"]:
     os.kill(r["tid"],signal.SIGSTOP);snapshot["irqbalance_stopped"].append({"tid":r["tid"],"start":r["start"]})
   except ProcessLookupError:pass
 default=IRQ/"default_smp_affinity"
 if snapshot["default_irq_affinity"] is not None:
  words=[(sum(1<<c for c in HK)>>(32*i))&0xffffffff for i in range(8)]
  default.write_text(",".join(f"{v:08x}" for v in reversed(words)).lstrip("0,")+"\n")
 for name,original in snapshot["irqs"].items():
  try:
   (IRQ/name).write_text(compact(expand(original)&HK or HK)+"\n")
   snapshot["irq_changed"].append(name)
  except OSError as e:failures.append({"irq":name,"errno":e.errno})
 return failures
def audit():
 external=[];kernel=[];verified=[];nonrunnable=[]
 for tid in tids():
  try:
   r=info(tid);path=group(tid)
   if exempt(path):exit_guard.observe(r,path);continue
   if not r["kernel"] and exit_guard.nonrunnable(r):nonrunnable.append({**r,"group":path});continue
   mask=set(os.sched_getaffinity(tid));overlap=mask&RES
   if overlap and not r["kernel"]:
    transition=exit_guard.verify(r,path)
    if transition:verified.append(transition);continue
   if overlap:(kernel if r["kernel"] else external).append({**r,"group":path,"overlap":compact(overlap)})
  except (FileNotFoundError,ProcessLookupError):continue
 return {"unix":time.time(),"outside_userspace_overlap":external,"kernel_overlap":kernel,
         "verified_exempt_exit_transitions":verified,"nonrunnable_userspace":nonrunnable,
         "bench_cpuset":api("GET",f"/containers/{a.bench_name}/json")["HostConfig"]["CpusetCpus"],
         "parent_cpuset":(CG/bench_parent/"cpuset.cpus").read_text().strip(),
         "parent_cpu_exclusive":(CG/bench_parent/"cpuset.cpu_exclusive").read_text().strip(),
         "cpu_exclusive_flag":(CG/bench_group/"cpuset.cpu_exclusive").read_text().strip()}
def restore():
 errors=[]
 for name in (bench_group,bench_parent):
  try:(CG/name/"cpuset.cpu_exclusive").write_text(snapshot["experiment_groups"][name]["exclusive"]+"\n")
  except OSError as e:errors.append({"kind":"exclusive_restore","group":name,"error":repr(e)})
 try:set_group(bench_parent,expand(snapshot["experiment_groups"][bench_parent]["cpus"]))
 except OSError as e:errors.append({"kind":"experiment_parent_restore","error":repr(e)})
 names=sorted(snapshot["groups"],key=lambda n:len(n.split("/")))
 for name in names:
  try:
   path=CG/name/"cpuset.cpus"
   if path.exists():set_group(name,expand(path.read_text())|expand(snapshot["groups"][name]["cpus"]))
  except OSError as e:errors.append({"kind":"group_expand","group":name,"error":repr(e)})
 for name in reversed(names):
  try:set_group(name,expand(snapshot["groups"][name]["cpus"]))
  except OSError as e:errors.append({"kind":"group_restore","group":name,"error":repr(e)})
 restored=gone=terminal=0
 for r in snapshot["threads"].values():
  try:
   current=info(r["tid"])
   if current["start"]!=r["start"]:gone+=1;continue
   if exit_guard.nonrunnable(current):terminal+=1;continue
   os.sched_setaffinity(r["tid"],set(r.get("restore_affinity",r["affinity"])));restored+=1
  except (FileNotFoundError,ProcessLookupError):gone+=1
  except OSError as e:
   try:
    if exit_guard.nonrunnable(info(r["tid"])):terminal+=1;continue
   except (FileNotFoundError,ProcessLookupError):gone+=1;continue
   if not r["kernel"]:errors.append({"kind":"thread_restore","tid":r["tid"],"error":repr(e)})
 for name in snapshot["irq_changed"]:
  try:
   if (IRQ/name).exists():(IRQ/name).write_text(snapshot["irqs"][name]+"\n")
  except OSError as e:errors.append({"kind":"irq_restore","irq":name,"error":repr(e)})
 if snapshot.get("default_irq_affinity") is not None:
  try:(IRQ/"default_smp_affinity").write_text(snapshot["default_irq_affinity"]+"\n")
  except OSError as e:errors.append({"kind":"default_irq_restore","error":repr(e)})
 for r in snapshot["irqbalance_stopped"]:
  try:
   if info(r["tid"])["start"]==r["start"]:os.kill(r["tid"],signal.SIGCONT)
  except (ProcessLookupError,FileNotFoundError):pass
 for name,v in snapshot["containers"].items():
  try:
   api("POST",f"/containers/{name}/update",{"CpusetCpus":v["cpuset"]})
   current=api("GET",f"/containers/{name}/json")["State"]["Paused"]
   if current!=v["paused"]:api("POST",f"/containers/{name}/"+("pause" if v["paused"] else "unpause"))
  except Exception as e:errors.append({"kind":"container_restore","name":name,"error":repr(e)})
 mismatch=[]
 for r in snapshot["threads"].values():
  if r["kernel"]:continue
  try:
   current=info(r["tid"])
   if current["start"]==r["start"] and not exit_guard.nonrunnable(current) and set(os.sched_getaffinity(r["tid"]))!=set(r.get("restore_affinity",r["affinity"])):
    mismatch.append(r["tid"])
  except (FileNotFoundError,ProcessLookupError):pass
 write("restored.json",{"complete":not errors and not mismatch,"errors":errors,"affinity_mismatches":mismatch,
       "restored_threads":restored,"exited_or_reused_threads":gone,"terminal_threads_skipped":terminal,
       "new_thread_inherited_masks_released":sum(not r.get("original_affinity_observed",True) for r in snapshot["threads"].values()),
       "ended_unix":time.time(),
       "containers":{n:api("GET",f"/containers/{n}/json")["HostConfig"]["CpusetCpus"] for n in snapshot["containers"]}})
 if errors or mismatch:raise RuntimeError(("restoration not complete",errors,mismatch))
from exempt_exit_guard import ExemptExitGuard
exit_guard=ExemptExitGuard(info,group,exempt,snapshot["exempt_thread_provenance"],event)
capture_groups();capture_threads();snapshot_irq()
initial_group_names=set(snapshot["groups"])
initial_affinity_by_tid={r["tid"]:set(r["affinity"]) for r in snapshot["threads"].values()}
session_active=False
write("snapshot.json",snapshot)
write("plan.json",{"complete":True,"reserved_logical":len(RES),"housekeeping_logical":len(HK),
 "outside_groups":len(snapshot["groups"]),"outside_threads":len(snapshot["threads"]),"irq_entries":len(snapshot["irqs"]),
 "reserve":compact(RES),"housekeeping":compact(HK),"container_expansion_supported":RES<=expand((CG/bench_group).parent.joinpath("cpuset.cpus").read_text())})
if a.plan:
 print("ISOLATION_PLAN",len(RES),len(HK),len(snapshot["groups"]),len(snapshot["threads"]),flush=True);raise SystemExit(0)
assert a.wrapper_pid and not (OUT/"ready.json").exists()
wrapper_start=info(a.wrapper_pid)["start"]
def stop(signum,frame):raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
try:
 session_active=True
 for name,v in OTHERS.items():
  if not v["State"]["Paused"]:api("POST",f"/containers/{name}/pause")
 set_group(bench_parent,expand((CG/bench_parent/"cpuset.cpus").read_text())|RES)
 api("POST",f"/containers/{a.bench_name}/update",{"CpusetCpus":compact(RES)})
 constrain_groups();failures=constrain_threads();irq_failures=constrain_irq()
 set_group(bench_parent,RES)
 # Runtime-created root cgroups can appear between the full inventory and
 # acquiring exclusivity. Retry only this setup step, never measured samples.
 for attempt in range(5):
  try:
   (CG/bench_parent/"cpuset.cpu_exclusive").write_text("1\n");break
  except OSError as e:
   if e.errno!=errno.EINVAL or attempt==4:raise
   conflicts=[]
   for path in CG.iterdir():
    cpu_file=path/"cpuset.cpus"
    if path.is_dir() and path.name!=bench_parent and cpu_file.exists():
     overlap=expand(cpu_file.read_text())&RES
     if overlap:conflicts.append({"group":path.name,"overlap":compact(overlap)})
   event("exclusive_setup_retry",attempt=attempt,conflicts=conflicts)
   capture_groups();capture_threads();write("snapshot.json",snapshot)
   constrain_groups();constrain_threads()
 (CG/bench_group/"cpuset.cpu_exclusive").write_text("1\n")
 # Docker setup can create root containerd threads after the first inventory.
 # Capture and relocate them before readiness; the final exclusion audit stays strict.
 refreshed=capture_groups()|capture_threads()
 write("snapshot.json",snapshot)
 if refreshed:
  constrain_groups();constrain_threads();event("post_setup_inventory_refreshed")
 initial=audit();assert not initial["outside_userspace_overlap"],initial["outside_userspace_overlap"]
 write("ready.json",{"complete":True,"audit":initial,"immovable_kernel_affinity":failures,"irq_write_failures":irq_failures,
 "scope":"Separate root cgroup with exclusive parent and leaf, plus effective userspace exclusion. Kernel-bound work and managed IRQ exceptions recorded."})
 event("isolation_ready",kernel_overlap=len(initial["kernel_overlap"]),irq_failures=len(irq_failures))
 deadline=time.monotonic()+a.max_seconds
 while time.monotonic()<deadline and not (OUT/"STOP").exists():
  try:
   if info(a.wrapper_pid)["start"]!=wrapper_start:break
  except (FileNotFoundError,ProcessLookupError):break
  changed=capture_groups()|capture_threads()
  if changed:
   write("snapshot.json",snapshot);constrain_groups();constrain_threads()
  r=audit()
  with (OUT/"audits.jsonl").open("a") as f:f.write(json.dumps(r,separators=(",",":"))+"\n")
  if r["outside_userspace_overlap"]:raise RuntimeError(("external userspace escaped isolation",r))
  time.sleep(10)
except BaseException as e:
 write("session_error.json",{"error":repr(e),"traceback":traceback.format_exc()})
 if not isinstance(e,SystemExit):raise
finally:
 write("snapshot.json",snapshot)
 restore();event("isolation_restored")
