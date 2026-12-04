"""Remove only closed IPC objects newly created by the specified model load."""
from pathlib import Path
import argparse,json,os,time
assert Path("/.dockerenv").exists()
# Matching owner UID can inspect the serving processes in this Docker namespace.
if os.geteuid()==0:
 os.setgroups([]);os.setgid(495);os.setuid(1458538)
p=argparse.ArgumentParser();p.add_argument("--status",required=True);p.add_argument("--failed",action="store_true");args=p.parse_args()
status=Path(args.status);d=json.loads(status.read_text())
assert d["complete"] or (args.failed and d.get("error")),"Failed cleanup requires an explicit flag and recorded failure"
assert not Path(f"/proc/{d['server_pid']}").exists()
before=set(d["ipc_before"])
targets=[p for p in Path("/dev/shm").glob("deepspeed_allreduce_buffer_1458538_*") if p.name not in before]
for p in targets:assert p.stat().st_uid==1458538 and p.stat().st_mtime>=d["started_unix"]
stats={(p.stat().st_dev,p.stat().st_ino) for p in targets}
for proc in Path("/proc").iterdir():
 if not proc.name.isdecimal():continue
 try:cmd=(proc/"cmdline").read_bytes()
 except (FileNotFoundError,PermissionError):continue
 assert b"sglang.launch_server" not in cmd,("live model",proc.name)
 try:fds=list((proc/"fd").iterdir())
 except (FileNotFoundError,PermissionError):fds=[]
 for fd in fds:
  try:s=fd.stat()
  except (FileNotFoundError,PermissionError):continue
  assert (s.st_dev,s.st_ino) not in stats,("still open",fd)
 try:maps=(proc/"maps").read_text()
 except (FileNotFoundError,PermissionError):continue
 assert all(str(p) not in maps for p in targets),("still mapped",proc.name)
record={"status":str(status),"removed":[{"name":p.name,"bytes":p.stat().st_size} for p in targets],
 "scope":"New objects since this finished load; audited at owner UID; no process has them open or mapped."}
for p in targets:p.unlink()
record["free_bytes_after"]=os.statvfs("/dev/shm").f_bavail*os.statvfs("/dev/shm").f_frsize
(status.parent/"ipc_cleanup.json").write_text(json.dumps(record,indent=2)+"\n")
print("DECODE_IPC_CLEANED",json.dumps(record),flush=True)
