"""Stage runner. All loads isolated; analysis refuses incomplete/noisy Stage0."""
from pathlib import Path
import argparse,json,subprocess,sys
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;ROOT=Path("/workspace")
p=argparse.ArgumentParser();p.add_argument("--stage",choices=("stage0","adjudication","prefill","decode","scaling","natural"),required=True)
p.add_argument("--run",required=True)
p.add_argument("--stage0-root",help="Completed three-load Stage0 from the current serving/native revision.")
a=p.parse_args()
OUT=ROOT/"reports/kda_system/paper_clean_20261207"/a.run
if a.stage!="stage0":
 assert a.stage0_root,"Formal campaign requires --stage0-root; no scan before Stage0 acceptance."
 gate_root=Path(a.stage0_root)
 gate=json.loads((gate_root/"publication_check.json").read_text())
 assert gate["stage0"] and gate["strict_pass"] and gate["complete_loads"]==3,("Stage0 rejected",gate_root)
 receipt=json.loads((HERE/"build_receipt.json").read_text())
 for n in range(3):
  status=json.loads((gate_root/f"load{n}"/"status.json").read_text())
  assert status["complete"] and status["native_receipt"]==receipt,("Stale Stage0 native revision",n)
  import hashlib
  for name,expected in status["source_sha256"].items():
   assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected,("Stale Stage0 serving source",n,name)
if a.stage in ("prefill","decode","scaling","natural"):
 final=json.loads((HERE/"final_selection.json").read_text())
 assert final["complete"],final
configs={"stage0":"stage0.json","adjudication":"adjudication.json","prefill":"prefill_matrix.json","decode":"decode.json","natural":"natural_check.json"}
for load in range(3):
 settings=[(P,HERE/f"scaling{P}.json") for P in (32,48,64,80)] if a.stage=="scaling" else [(64,HERE/configs[a.stage])]
 if a.stage=="scaling":
  import random
  random.Random(61207+load).shuffle(settings)
 for P,config in settings:
  folder=OUT/str(P) if a.stage=="scaling" else OUT
  print("LOAD_BOUNDARY_BEGIN",a.stage,load,P,flush=True)
  subprocess.run([sys.executable,str(HERE/"run_serving.py"),"--config",str(config),"--load",str(load),"--dest",str(folder)],check=True)
  print("LOAD_BOUNDARY_END",a.stage,load,P,flush=True)
  if a.stage=="stage0":
   subprocess.run([sys.executable,str(HERE/"load_gate.py"),str(folder/("load"+str(load)))],check=True)
   subprocess.run([sys.executable,str(HERE/"validate_captures.py"),str(folder/("load"+str(load))/"captures"),
    "--output",str(folder/("numeric_load"+str(load)+".json")),"--cores",str(P)],check=True)
folders=[OUT/str(P) for P in (32,48,64,80)] if a.stage=="scaling" else [OUT]
for folder in folders:
 cmd=[sys.executable,str(HERE/"analyze.py"),str(folder)]
 if a.stage=="stage0":cmd.append("--stage0")
 subprocess.run(cmd,check=True)
print("CLEAN_STAGE_COMPLETE",a.stage,OUT,flush=True)
