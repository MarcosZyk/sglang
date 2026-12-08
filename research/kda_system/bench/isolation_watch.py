"""Fail fast when the strict isolation controller reports a failure. Docker only."""
from pathlib import Path
import json,os,signal,threading,time
assert Path("/.dockerenv").exists()
def require_live(folder):
 folder=Path(folder)
 if not (folder/"ready.json").exists() or (folder/"session_error.json").exists() or (folder/"restored.json").exists():
  raise RuntimeError("ISOLATION_NOT_LIVE: "+str(folder))
 heartbeat=folder/"audits.jsonl" if (folder/"audits.jsonl").exists() else folder/"ready.json"
 if time.time()-heartbeat.stat().st_mtime>60:
  raise RuntimeError("ISOLATION_HEARTBEAT_STALE: "+str(folder))
class IsolationWatch:
 def __init__(self,folder,output,interval=.2,cpu=None):
  self.folder=Path(folder);self.output=Path(output);self.interval=interval
  self.cpu=min(os.sched_getaffinity(0)) if cpu is None else cpu
  self.server=None;self.failure=None;self.stop=threading.Event();self.started=time.time();self.checks=0;self.lock=threading.RLock()
  require_live(self.folder)
  self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def check(self):
  with self.lock:
   self.checks+=1
   if self.failure:raise RuntimeError("CONTINUOUS_ISOLATION_FAILURE: "+self.failure["error"])
   try:require_live(self.folder)
   except BaseException as e:
    self.failure={"unix":time.time(),"error":repr(e),"controller":str(self.folder)}
    self.output.parent.mkdir(parents=True,exist_ok=True)
    self.output.write_text(json.dumps(self.failure,indent=2)+"\n")
    self.terminate_server()
    raise
 def terminate_server(self):
  process=self.server
  if process is not None and process.poll() is None:
   try:
    if os.getpgid(process.pid)==process.pid:os.killpg(process.pid,signal.SIGTERM)
   except ProcessLookupError:pass
 def register_server(self,process):
  self.server=process
  try:self.check()
  except BaseException:
   self.terminate_server();raise
 def run(self):
  try:os.sched_setaffinity(0,{self.cpu})
  except BaseException as e:
   with self.lock:
    self.failure={"unix":time.time(),"error":repr(e),"controller":str(self.folder),"monitor_cpu":self.cpu}
    self.output.write_text(json.dumps(self.failure,indent=2)+"\n")
    self.terminate_server()
   return
  while not self.stop.wait(self.interval):
   try:self.check()
   except BaseException:return
 def close(self):
  self.stop.set();self.thread.join(3)
