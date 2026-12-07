"""Serialize pilot and three complete loads; preserve statuses and release own IPC."""
from pathlib import Path
import argparse,json,subprocess,sys,os
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/decode_paper_20261203"
p=argparse.ArgumentParser();p.add_argument("--pilot-only",action="store_true");args=p.parse_args()
DEST.mkdir(parents=True,exist_ok=True);os.chown(DEST,1458538,495)
def worker_user():
 os.setgroups([]);os.setgid(495);os.setuid(1458538)
runs=[]
jobs=[["--seed","99","--pilot","--batches","2","16","--rounds","1","--output-tokens","8"]]
if not args.pilot_only:jobs += [["--seed",str(seed)] for seed in (0,1,2)]
for argv in jobs:
 before=set((DEST/"serving").glob("*/status.json")) if (DEST/"serving").exists() else set()
 subprocess.run([sys.executable,str(HERE/"run_serving.py"),*argv],check=True,preexec_fn=worker_user)
 new=set((DEST/"serving").glob("*/status.json"))-before
 assert len(new)==1,new
 status=new.pop();d=json.loads(status.read_text());assert d["complete"]
 runs.append(str(status.relative_to(DEST)))
 (DEST/"campaign_runs.json").write_text(json.dumps({"complete":False,"runs":runs},indent=2)+"\n")
 # Root orchestration can audit every process before releasing this load's IPC.
 print("CLEANUP_CHECK",status,flush=True)
 subprocess.run([sys.executable,str(HERE/"cleanup_ipc.py"),"--status",str(status)],check=True)
(DEST/"campaign_runs.json").write_text(json.dumps({"complete":True,"runs":runs},indent=2)+"\n")
print("DECODE_CAMPAIGN_COMPLETE",flush=True)
