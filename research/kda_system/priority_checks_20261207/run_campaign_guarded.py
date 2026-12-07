"""Frozen clients/native kernels with continuous guard and strict phase gates."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,time
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--dest",required=True)
p.add_argument("--loads",type=int,default=3);p.add_argument("--start-load",type=int,default=0);a=p.parse_args()
ROOT=Path(a.dest);config=json.loads(Path(a.config).read_text());stem=Path(a.config).stem
kind="balanced" if stem=="prefill_trend" else "capped" if stem.startswith("decode_capped") else "t8" if stem=="s3_t8" else "priority"
implementation="run_serving_"+kind+".py"
from isolation_watch import require_live
from analyze_priority import analyze
live=lambda:require_live(ROOT/"isolation")
live()
names=["run_campaign_guarded.py","run_serving_guarded.py","isolation_watch.py",implementation,
 "analyze_priority.py","isolation_control.py","exempt_exit_guard.py"]
state={"complete":False,"config":config,"started_unix":time.time(),"requested_loads":a.loads,
 "start_load":a.start_load,"loads":[],"source_sha256":{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in names},
 "clean_native_receipt":json.loads((CLEAN/"build_receipt.json").read_text()),
 "config_sha256":hashlib.sha256(Path(a.config).read_bytes()).hexdigest(),"aa_auto_abort":False,
 "continuous_isolation_guard":True,"implementation":implementation}
def save():(ROOT/"campaign.json").write_text(json.dumps(state,indent=2)+"\n")
def run(command):
 live();subprocess.run(command,check=True);live()
save()
try:
 for load in range(a.start_load,a.start_load+a.loads):
  live();print("PRIORITY_LOAD_BEGIN",config["study"],config["cores"],load,flush=True)
  run([sys.executable,str(HERE/"run_serving_guarded.py"),"--implementation",implementation,
   "--config",a.config,"--load",str(load),"--dest",str(ROOT)])
  receipt=json.loads((ROOT/f"load{load}/guarded_runner_receipt.json").read_text());assert receipt["complete"] and not receipt["failure"]
  captures=str(ROOT/f"load{load}/captures")
  run([sys.executable,str(CLEAN/"validate_captures.py"),captures,"--output",str(ROOT/f"numeric_load{load}.json"),"--cores",str(config["cores"])])
  if kind!="priority":
   run([sys.executable,str(HERE/f"validate_{kind}.py"),captures,"--output",str(ROOT/f"{kind}_numeric_load{load}.json"),"--cores",str(config["cores"])])
  result=analyze(ROOT,config)
  state["loads"].append({"load":load,"numeric_complete":True,"max_aa_pct":max(r["max_aa_pct"] for r in result["rows"])});save()
  print("PRIORITY_LOAD_COMPLETE",config["study"],config["cores"],load,state["loads"][-1],flush=True)
 state["complete"]=True;state["finished_unix"]=time.time();save()
 print("PRIORITY_COLLECTION_COMPLETE",config["study"],result["main_requests"],result["collection_complete"],flush=True)
except BaseException as e:
 state["error"]=repr(e);state["finished_unix"]=time.time();save()
 if list(ROOT.glob("load[0-9]*")):analyze(ROOT,config)
 raise
