"""Private-container IPC lifecycle receipts; programs run inside Docker only."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,re,stat
assert Path('/.dockerenv').exists()
R=Path('/workspace')
p=argparse.ArgumentParser()
p.add_argument('--snapshot');p.add_argument('--apply-allowlist');p.add_argument('--clean-delta')
p.add_argument('--report');p.add_argument('--attempt');p.add_argument('--min-free',type=int,default=0)
p.add_argument('--freeze-plan');a=p.parse_args()
UID=1458538
def path(s):
 q=R/s;assert q.is_relative_to(R);return q
def sha(q):return hashlib.sha256(q.read_bytes()).hexdigest()
def write(q,x):
 q.parent.mkdir(exist_ok=True,parents=True);tmp=q.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(q)
def allowed(name):
 return bool(re.fullmatch(r'deepspeed_allreduce_buffer_1458538_[A-Za-z0-9_.-]+_[0-9]+_[0-9]+',name) or re.fullmatch(r'sglang_loads_[A-Za-z0-9_.-]+\.shm',name))
def collect():
 v=os.statvfs('/dev/shm');objects={}
 for q in Path('/dev/shm').iterdir():
  try:
   s=q.lstat()
   if not stat.S_ISREG(s.st_mode):continue
   match=re.search(r'_([0-9]+)_[0-9]+$',q.name)
   objects[q.name]=dict(name=q.name,uid=s.st_uid,inode=s.st_ino,bytes=s.st_size,blocks=s.st_blocks,allocated=s.st_blocks*512,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,effective_nccl_port=int(match.group(1)) if q.name.startswith('deepspeed_allreduce_buffer_') and match else None)
  except FileNotFoundError:pass
 refs={name:[] for name in objects};unreadable=[]
 for proc in Path('/proc').iterdir():
  if not proc.name.isdigit():continue
  try:
   for line in (proc/'maps').read_text().splitlines():
    fields=line.split(maxsplit=5)
    if len(fields)<6:continue
    target=fields[5].removesuffix(' (deleted)')
    if target.startswith('/dev/shm/') and Path(target).name in refs:refs[Path(target).name].append(dict(pid=int(proc.name),kind='maps'))
   for fd in (proc/'fd').iterdir():
    try:
     target=os.readlink(fd).removesuffix(' (deleted)')
     if target.startswith('/dev/shm/') and Path(target).name in refs:refs[Path(target).name].append(dict(pid=int(proc.name),kind='fd',fd=fd.name))
    except PermissionError:unreadable.append(int(proc.name))
    except (FileNotFoundError,ProcessLookupError,OSError):pass
  except (FileNotFoundError,ProcessLookupError):pass
  except PermissionError:unreadable.append(int(proc.name))
 for name,x in objects.items():x['references']=refs[name];x['refcount']=len(refs[name])
 return dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),ipc_namespace=os.readlink('/proc/self/ns/ipc'),total_bytes=v.f_blocks*v.f_frsize,free_bytes=v.f_bavail*v.f_frsize,objects=list(objects.values()),unreadable_pids=sorted(set(unreadable)))
def cleanup(expected,report,scope):
 before=collect();current={x['name']:x for x in before['objects']};results=[]
 assert not before['unreadable_pids'],'Cannot prove absence of references for unreadable PIDs'
 for target in expected:
  name=target['name'];assert allowed(name) and target['uid']==UID
  x=current.get(name)
  if x is None:results.append(dict(name=name,action='already_absent',idempotent=True));continue
  assert x['uid']==target['uid'] and x['inode']==target['inode'] and x['bytes']==target['bytes'],(name,'identity/size changed')
  if x['refcount']:
   results.append(dict(name=name,action='retained_active',references=x['references']));continue
  q=Path('/dev/shm')/name;s=q.lstat()
  assert stat.S_ISREG(s.st_mode) and s.st_uid==UID and s.st_ino==target['inode'] and s.st_size==target['bytes'],(name,'identity changed before unlink')
  q.unlink();results.append(dict(name=name,action='unlinked',uid=x['uid'],inode=x['inode'],bytes=x['bytes'],blocks=x['blocks'],allocated=x['allocated'],effective_nccl_port=x['effective_nccl_port'],refcount=0))
 after=collect();record=dict(scope=scope,before=before,after=after,results=results,freed_bytes=after['free_bytes']-before['free_bytes'],complete=all(x['action']!='retained_active' for x in results),helper_sha256=sha(Path(__file__)))
 if report.exists():history=json.loads(report.read_text()).get('runs',[])
 else:history=[]
 write(report,dict(runs=history+[record]));print('IPC CLEANUP',len(expected),'objects;freed',record['freed_bytes'],'complete',record['complete'],flush=True)
 assert record['complete'],'Owned IPC still has active references; retained rather than removed'
if a.snapshot:
 x=collect();write(path(a.snapshot),x);print('IPC SNAPSHOT',len(x['objects']),'free',x['free_bytes'],flush=True)
 assert x['free_bytes']>=a.min_free,'Insufficient private /dev/shm before launch'
elif a.apply_allowlist:
 assert a.report
 manifest=json.loads(path(a.apply_allowlist).read_text())
 cleanup(manifest['objects'],path(a.report),'Explicit four objects owned by ended flow_model/v2/v3 attempts; all other history retained')
elif a.clean_delta:
 assert a.report and a.attempt
 original=json.loads(path(a.clean_delta).read_text());now=collect();seen={(x['name'],x['inode']) for x in original['objects']}
 attempt=path(a.attempt);s=json.loads((attempt/'status.json').read_text()) if (attempt/'status.json').exists() else None
 if s is None:
  cleanup([],path(a.report),'No controller launch receipt; no objects are attributed or removed')
  raise SystemExit(0)
 started=datetime.datetime.fromisoformat(s['started_utc']).timestamp()*1e9
 expected=[x for x in now['objects'] if allowed(x['name']) and x['uid']==UID and (x['name'],x['inode']) not in seen and x['ctime_ns']>=started]
 cleanup(expected,path(a.report),'Only this serialized attempt newly-created same-uid allreduce/load_snapshot objects after own server shutdown; preexisting history retained')
elif a.freeze_plan:
 d=path(a.freeze_plan);q=d/'ipc_lifecycle_plan.json';assert not q.exists()
 files=[Path(__file__),R/'research/kda_system/run_flow_model_v4.sh',d/'plan.json',d/'shm_before.json']
 initial=R/'reports/kda_system/flow_model_ipc_20261110/cleanup_manifest.json'
 if initial.exists():files.append(initial)
 write(q,dict(frozen_before_model_timing=True,model_plan_sha256=sha(d/'plan.json'),scope='Private amx-a3b-bench IPC; retain all preexisting historical objects; after own controller/server termination clean only newly-created same-uid allreduce/load_snapshot delta with identity/size/no-reference checks',hashes={str(x.relative_to(R)):sha(x) for x in files}))
 print('IPC LIFECYCLE PLAN FROZEN',flush=True)
else:p.error('Select one operation')
