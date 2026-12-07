"""Remove only this UID's unreferenced temporary all-reduce buffers in Docker."""
from pathlib import Path
import json,os,time
def cleanup():
 assert Path("/.dockerenv").exists()
 candidates={p.name:p for p in Path("/dev/shm").glob("deepspeed_allreduce_buffer_"+str(os.getuid())+"_*")}
 used=set();unreadable=[]
 for proc in Path("/proc").iterdir():
  if not proc.name.isdigit():continue
  try:
   text=(proc/"maps").read_text()
   for name in candidates:
    if "/dev/shm/"+name in text:used.add(name)
   for fd in (proc/"fd").iterdir():
    try:target=os.readlink(fd)
    except FileNotFoundError:continue
    for name in candidates:
     if target=="/dev/shm/"+name:used.add(name)
  except FileNotFoundError:continue
  except PermissionError:unreadable.append(proc.name)
 if unreadable:
  v=os.statvfs("/dev/shm")
  return {"unix":time.time(),"removed":[],"deferred_unreadable_pids":unreadable,"available_bytes":v.f_bavail*v.f_frsize}
 removed=[]
 for name,path in candidates.items():
  if name in used:continue
  try:s=path.stat()
  except FileNotFoundError:continue
  assert s.st_uid==os.getuid()
  removed.append({"name":name,"bytes":s.st_size,"mtime":s.st_mtime})
  path.unlink()
 v=os.statvfs("/dev/shm")
 return {"unix":time.time(),"removed":removed,"retained_in_use":sorted(used),"available_bytes":v.f_bavail*v.f_frsize}
if __name__=="__main__":
 print(json.dumps(cleanup(),indent=2))
