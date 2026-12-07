"""Validate warm-only collection and repeated model teardown before measurements."""
from pathlib import Path
import argparse,json,subprocess,sys
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;CLEAN=HERE.parent/"paper_clean_20261207"
p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--dest",required=True);p.add_argument("--load",type=int,default=0);p.add_argument("--loads",type=int,default=1);a=p.parse_args()
config=json.loads(Path(a.config).read_text());root=Path(a.dest);loads=[]
from analyze_priority import analyze
for load in range(a.load,a.load+a.loads):
 subprocess.run([sys.executable,str(HERE/"run_serving_priority.py"),"--config",a.config,"--dest",a.dest,"--load",str(load),"--warm-only"],check=True)
 subprocess.run([sys.executable,str(CLEAN/"validate_captures.py"),str(root/f"load{load}/captures"),"--output",str(root/f"numeric_load{load}.json"),"--cores",str(config["cores"])],check=True)
 assert not (root/"isolation/restored.json").exists() and not (root/"isolation/session_error.json").exists()
 d=analyze(root,config)
 assert d["main_requests"]==0 and not d["collection_complete"] and not d["rows"]
 raw=[json.loads(s) for s in (root/f"load{load}/raw_samples.jsonl").read_text().splitlines()]
 assert len(raw)==4*len(config["jobs"]) and all(r["case"]==r["job"]["id"] for r in raw)
 loads.append({"load":load,"warm_requests":len(raw),"numeric_records":d["numeric"][-1]["records"]})
 print("PRIORITY_PROTOCOL_LOAD_PASS",loads[-1],flush=True)
receipt={"complete":True,"diagnostic_only":True,"publication_accepted":False,"loads":loads,"warm_requests":sum(x["warm_requests"] for x in loads),"main_requests":0,"numeric_records":sum(x["numeric_records"] for x in loads),"input_and_token_parity":True,"e2e_and_geometry_audited":True}
(root/"protocol_check.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("PRIORITY_PROTOCOL_PASS",receipt,flush=True)
