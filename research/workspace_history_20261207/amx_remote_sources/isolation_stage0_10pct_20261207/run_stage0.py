"""Three independent fixed-P64 loads; early rejection never discards samples."""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,sys,time
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
p=argparse.ArgumentParser();p.add_argument("--run",required=True);a=p.parse_args()
ROOT=Path("/workspace/reports/kda_system/isolation_stage0_10pct_20261207")/a.run
assert (ROOT/"isolation/ready.json").exists()
from analyze_stage0 import analyze
state={"complete":False,"started_unix":time.time(),"policy":json.loads((HERE/"quality_policy.json").read_text()),
 "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")},
 "clean_native_receipt":json.loads((CLEAN/"build_receipt.json").read_text()),"loads":[]}
def save():(ROOT/"campaign.json").write_text(json.dumps(state,indent=2)+"\n")
save()
try:
 for load in range(3):
  assert not (ROOT/"isolation/session_error.json").exists()
  assert not (ROOT/"isolation/restored.json").exists(),"isolation ended before measurement"
  print("ISOLATED_STAGE0_LOAD_BEGIN",load,flush=True)
  subprocess.run([sys.executable,str(CLEAN/"run_serving.py"),"--config",str(HERE/"stage0.json"),
   "--load",str(load),"--dest",str(ROOT)],check=True)
  subprocess.run([sys.executable,str(CLEAN/"validate_captures.py"),str(ROOT/f"load{load}/captures"),
   "--output",str(ROOT/f"numeric_load{load}.json"),"--cores","64"],check=True)
  result=analyze(ROOT)
  single=[]
  for r in result["required"]:
   pairs=[p for p in result["pairs"] if p["case"]==r["case"] and p["metric"]==r["metric"] and p["load"]==load]
   assert len(pairs)==5
   single.append({"case":r["case"],"metric":r["metric"],"max_aa_pct":max(p["aa_pct"] for p in pairs)})
  passed=len(single)==6 and all(r["max_aa_pct"]<=10 for r in single)
  state["loads"].append({"load":load,"accepted_10pct":passed,"rows":single});save()
  print("ISOLATED_STAGE0_LOAD_GATE",load,passed,single,flush=True)
  if not passed:raise RuntimeError(("Stage0 rejected at declared 10% threshold",load,single))
 state["complete"]=True;state["finished_unix"]=time.time();save()
 print("ISOLATED_STAGE0_MEASUREMENT_COMPLETE",result["stage0_measurement_gate_pass"],flush=True)
except BaseException as e:
 state["error"]=repr(e);state["finished_unix"]=time.time();save()
 if list(ROOT.glob("load[0-9]*")):analyze(ROOT)
 raise
