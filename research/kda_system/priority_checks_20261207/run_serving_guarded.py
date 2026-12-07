"""Run the frozen client with a continuous isolation guard; no native changes."""
from pathlib import Path
import argparse,hashlib,json,runpy,subprocess,sys,time,urllib.request
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument("--implementation",required=True)
a,rest=p.parse_known_args()
assert a.implementation in ("run_serving_priority.py","run_serving_balanced.py","run_serving_capped.py","run_serving_t8.py")
root=Path(rest[rest.index("--dest")+1]);load=int(rest[rest.index("--load")+1]);folder=root/f"load{load}"
from isolation_watch import IsolationWatch
watch=IsolationWatch(root/"isolation",folder/"isolation_failure_observed.json")
original_popen=subprocess.Popen;original_urlopen=urllib.request.urlopen
def guarded_popen(*args,**kwargs):
 if kwargs.get("start_new_session"):watch.check()
 process=original_popen(*args,**kwargs)
 if kwargs.get("start_new_session"):watch.register_server(process)
 return process
class Response:
 def __init__(self,response):self.response=response
 def __enter__(self):self.response.__enter__();watch.check();return self
 def __exit__(self,*args):
  value=self.response.__exit__(*args);watch.check();return value
 def __iter__(self):
  for line in self.response:
   watch.check();yield line
 def __getattr__(self,name):return getattr(self.response,name)
def guarded_urlopen(*args,**kwargs):
 watch.check();result=original_urlopen(*args,**kwargs);watch.check();return Response(result)
subprocess.Popen=guarded_popen;urllib.request.urlopen=guarded_urlopen
success=False;error=None;started=time.time()
try:
 sys.argv=[str(HERE/a.implementation),*rest]
 runpy.run_path(str(HERE/a.implementation),run_name="__main__")
 watch.check();success=True
except BaseException as e:
 error=repr(e);raise
finally:
 watch.close();subprocess.Popen=original_popen;urllib.request.urlopen=original_urlopen
 folder.mkdir(parents=True,exist_ok=True)
 sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
 result={"complete":success and watch.failure is None,"failure":watch.failure,"error":error,
  "started_unix":started,"finished_unix":time.time(),"checks":watch.checks,"interval_seconds":watch.interval,
  "source_sha256":{name:sha(HERE/name) for name in ("run_serving_guarded.py","isolation_watch.py",a.implementation)},
  "scope":"Controller failure/restoration monitored before and during every request and server startup; server group terminated on failure. Strict controller unchanged; no overlap frames excused."}
 (folder/"guarded_runner_receipt.json").write_text(json.dumps(result,indent=2)+"\n")
