"""Run the final port's preflight serially in fresh one-core Docker processes."""
from pathlib import Path
import datetime,hashlib,json,os,subprocess,sys
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_v5_20261111";O=R/"reports/kda_system/gpu_naive_port_v5_20261111";O.mkdir(parents=True,exist_ok=True)
build=json.loads((O/"build.json").read_text());assert build["complete"]
for name,expected in build["hashes"].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==expected,name
record=dict(complete=False,checks=[],build=build,scope="Untimed one-core numerical/API preflight")
def save():(O/"PREFLIGHT.json").write_text(json.dumps(record,indent=2)+"\n")
save()
for script in ["validate.py","validate_stock_primitives.py","validate_adapter.py"]:
 log=O/(script.replace(".py",".log"));env=dict(os.environ);env["LD_PRELOAD"]=""
 with log.open("w") as stream:
  result=subprocess.run([sys.executable,str(S/script)],cwd=R,env=env,stdout=stream,stderr=subprocess.STDOUT)
 record["checks"].append(dict(script=script,exit_code=result.returncode,log=str(log.relative_to(R)),script_sha256=hashlib.sha256((S/script).read_bytes()).hexdigest()));save()
 print("PREFLIGHT",script,result.returncode,flush=True)
 if result.returncode:raise RuntimeError(log.read_text()[-7000:])
record.update(complete=True,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
print("ALL FINAL-PORT PREFLIGHTS PASSED",flush=True)
