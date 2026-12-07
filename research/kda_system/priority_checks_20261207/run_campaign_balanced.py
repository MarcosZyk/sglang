"""Run current clean kernels under the frozen priority protocol."""
from pathlib import Path
import argparse,hashlib,json,subprocess,sys,time
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--dest",required=True)
p.add_argument("--loads",type=int,default=3);p.add_argument("--start-load",type=int,default=0);a=p.parse_args()
ROOT=Path(a.dest);config=json.loads(Path(a.config).read_text())
assert (ROOT/"isolation/ready.json").exists()
from analyze_priority import analyze
state={"complete":False,"config":config,"started_unix":time.time(),"requested_loads":a.loads,
 "start_load":a.start_load,"loads":[],"source_sha256":{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ("run_campaign_balanced.py","run_serving_balanced.py","analyze_priority.py","isolation_control.py","exempt_exit_guard.py")},
 "clean_native_receipt":json.loads((CLEAN/"build_receipt.json").read_text()),
 "config_sha256":hashlib.sha256(Path(a.config).read_bytes()).hexdigest(),"aa_auto_abort":False}
def save():(ROOT/"campaign.json").write_text(json.dumps(state,indent=2)+"\n")
save()
try:
 for load in range(a.start_load,a.start_load+a.loads):
  assert not (ROOT/"isolation/session_error.json").exists() and not (ROOT/"isolation/restored.json").exists()
  print("PRIORITY_LOAD_BEGIN",config["study"],config["cores"],load,flush=True)
  subprocess.run([sys.executable,str(HERE/"run_serving_balanced.py"),"--config",a.config,"--load",str(load),"--dest",str(ROOT)],check=True)
  subprocess.run([sys.executable,str(CLEAN/"validate_captures.py"),str(ROOT/f"load{load}/captures"),
   "--output",str(ROOT/f"numeric_load{load}.json"),"--cores",str(config["cores"])],check=True)
  subprocess.run([sys.executable,str(HERE/"validate_balanced.py"),str(ROOT/f"load{load}/captures"),"--output",str(ROOT/f"balanced_numeric_load{load}.json"),"--cores",str(config["cores"])],check=True)
  result=analyze(ROOT,config)
  state["loads"].append({"load":load,"numeric_complete":True,"max_aa_pct":max(r["max_aa_pct"] for r in result["rows"])});save()
  print("PRIORITY_LOAD_COMPLETE",config["study"],config["cores"],load,state["loads"][-1],flush=True)
 state["complete"]=True;state["finished_unix"]=time.time();save()
 print("PRIORITY_COLLECTION_COMPLETE",config["study"],result["main_requests"],result["collection_complete"],flush=True)
except BaseException as e:
 state["error"]=repr(e);state["finished_unix"]=time.time();save()
 if list(ROOT.glob("load[0-9]*")):analyze(ROOT,config)
 raise
