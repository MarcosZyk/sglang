from pathlib import Path
import argparse,datetime,hashlib,json,os,signal,time
assert Path("/.dockerenv").exists()
R=Path("/workspace");a=argparse.ArgumentParser();a.add_argument("stage");args=a.parse_args();O=R/"reports/kda_system/cache_tuning_20261111"/args.stage;p=O/"active_worker.json"
receipt=dict(complete=True,stopped_owned_worker=False,utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
if p.exists():
 active=json.loads(p.read_text());pid=active["pid"]
 if not active["complete"] and Path(f"/proc/{pid}").exists():
  actual_tick=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
  cmd=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
  plan=O/"plan.json"
  assert actual_tick==active["start_tick"] and active["plan_sha256"]==hashlib.sha256(plan.read_bytes()).hexdigest()
  assert str(active["worker_rel"]).encode() in cmd and Path(f"/proc/{pid}").stat().st_uid==os.getuid()
  os.kill(pid,signal.SIGTERM);receipt["stopped_owned_worker"]=True;receipt["pid"]=pid
  for attempt in range(40):
   if not Path(f"/proc/{pid}").exists():break
   time.sleep(.05)
  if Path(f"/proc/{pid}").exists():
   tick=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
   assert tick==active["start_tick"];os.kill(pid,signal.SIGKILL)
(O/"WORKER_CLEANUP.json").write_text(json.dumps(receipt,indent=2)+"\n");print("WORKER CLEANUP",receipt,flush=True)
