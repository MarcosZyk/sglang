"""Docker fault injection for continuous isolation loss and server termination."""
from pathlib import Path
import json,os,subprocess,sys,tempfile,time
assert Path("/.dockerenv").exists()
from isolation_watch import IsolationWatch,require_live
root=Path(tempfile.mkdtemp(prefix="kda-isolation-watch-",dir="/workspace/.cache"))
records=[]
for name in ("session_error","restored"):
 d=root/name;d.mkdir();(d/"ready.json").write_text("{}")
 server=subprocess.Popen([sys.executable,"-c","import time; time.sleep(30)"],start_new_session=True)
 watch=IsolationWatch(d,d/"new_child"/"failure.json");watch.register_server(server)
 try:
  start=time.monotonic();(d/(name+".json")).write_text("{}")
  deadline=start+3
  while server.poll() is None and time.monotonic()<deadline:time.sleep(.01)
  elapsed=time.monotonic()-start
  assert server.poll() is not None and elapsed<1,(name,elapsed)
  assert watch.failure and json.loads(watch.output.read_text())["error"]
  try:watch.check()
  except RuntimeError:pass
  else:raise AssertionError("failure guard continued")
  records.append({"flag":name,"server_terminated":True,"elapsed_seconds":elapsed,"watch_interval_seconds":watch.interval,"failure":watch.failure})
 finally:
  watch.close()
  if server.poll() is None:server.terminate()
  server.wait(timeout=3)
try:require_live(root/"absent")
except RuntimeError:pass
else:raise AssertionError("missing ready accepted")
stale=root/"stale";stale.mkdir();(stale/"ready.json").write_text("{}");os.utime(stale/"ready.json",(time.time()-61,time.time()-61))
try:require_live(stale)
except RuntimeError:pass
else:raise AssertionError("stale heartbeat accepted")
result={"complete":True,"records":records,"missing_ready_rejected":True,"stale_heartbeat_rejected":True,
 "scope":"Fake durable controller flags under Docker; real dedicated server process group terminated. No host process or affinity changes."}
out=Path(__file__).resolve().parent/"evidence/isolation_watch_fault_injection.json"
out.write_text(json.dumps(result,indent=2)+"\n")
print("ISOLATION_WATCH_FAULT_INJECTION_OK",records,flush=True)
