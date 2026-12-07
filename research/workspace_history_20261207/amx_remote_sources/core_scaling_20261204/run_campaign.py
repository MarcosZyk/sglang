"""Four static pilots, numerical replay, then three independent loads per budget."""
from pathlib import Path
import hashlib,json,os,random,subprocess,sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/core_scaling_20261204"
CFG=json.loads((HERE/"config.json").read_text())
DEST.mkdir(parents=True,exist_ok=True);os.chown(DEST,1458538,495)
def worker():
 os.setgroups([]);os.setgid(495);os.setuid(1458538)
runs=[];index=DEST/"campaign_runs.json"
if index.exists():
 previous=json.loads(index.read_text())
 if previous.get("protocol") in ("static_v1","static_places_v2"):runs=list(previous["runs"])
done={}
for rel in runs:
 d=json.loads((DEST/rel).read_text());assert d["complete"] and d["config"]==CFG
 # Earlier completed pilots are preflight evidence only; main measurements require identical source.
 if not d["pilot"]:
  for name in ("runtime.py","core_binding.py","run_serving.py","decode_route.py","plugin/sitecustomize.py"):
   assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==d["source_sha256"][name]
 done[(d["seed"],d["cores"],d["pilot"])]=rel
specs=[(99,n,True) for n in (64,32,48,80)]
for seed in CFG["seeds"]:
 order=list(CFG["cores"]);random.Random(20261204+seed).shuffle(order)
 specs += [(seed,n,False) for n in order]
for seed,n,pilot in specs:
 if (seed,n,pilot) in done:continue
 argv=["--seed",str(seed),"--cores",str(n)]+(["--pilot"] if pilot else [])
 before=set((DEST/"serving").glob("*/status.json")) if (DEST/"serving").exists() else set()
 subprocess.run([sys.executable,str(HERE/"run_serving.py"),*argv],check=True,preexec_fn=worker)
 new=set((DEST/"serving").glob("*/status.json"))-before;assert len(new)==1
 status=new.pop();assert json.loads(status.read_text())["complete"]
 runs.append(str(status.relative_to(DEST)))
 index.write_text(json.dumps({"complete":False,"protocol":"static_places_v2","runs":runs},indent=2)+"\n")
 subprocess.run([sys.executable,str(HERE/"cleanup_ipc.py"),"--status",str(status)],check=True)
 if pilot and n==64:subprocess.run([sys.executable,str(HERE/"numerical_check.py")],check=True,preexec_fn=worker)
index.write_text(json.dumps({"complete":True,"protocol":"static_places_v2","runs":runs},indent=2)+"\n")
print("CORE_CAMPAIGN_COMPLETE",flush=True)
