"""Wait for a named preflight, stop that benchmark server, run fresh comparisons.

Run in amx-a3b-bench; the host then orchestrates the known amx-explore K3 pipeline.
This process does not touch either preserved serving container.
"""
from pathlib import Path
import argparse, datetime, hashlib, json, os, signal, subprocess, sys, time
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation/a3b';CODE=ROOT/'research/kda_system'
p=argparse.ArgumentParser();p.add_argument('--pilot-tag',required=True);a=p.parse_args()
launchpath=OUT/(a.pilot_tag+'_launch.json');clientpath=OUT/(a.pilot_tag+'_pilot.json');deadline=time.monotonic()+1800
state=dict(complete=False,active_stage='waiting_optimized_preflight',pilot_tag=a.pilot_tag,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
path=OUT/'coordinator_status.json'
def save():path.write_text(json.dumps(state,indent=2)+'\n')
def stop_pilot():
 if not launchpath.exists():return
 launch=json.loads(launchpath.read_text());pid=launch.get('launcher_pid')
 if pid is None:return
 proc=Path('/proc')/str(pid)
 if not proc.exists():return
 args=(proc/'cmdline').read_bytes().split(b'\0');assert a.pilot_tag.encode() in args and any(x.endswith(b'/servegen_a3b_launch.py') for x in args)
 os.kill(pid,signal.SIGTERM)
 for _ in range(150):
  if not proc.exists():return
  time.sleep(.2)
 child=launch.get('pid')
 if child and Path(f'/proc/{child}').exists():
  try:os.killpg(child,signal.SIGKILL)
  except ProcessLookupError:pass
 if proc.exists():os.kill(pid,signal.SIGKILL)
save()
try:
 while True:
  if clientpath.exists():
   client=json.loads(clientpath.read_text())
   if client.get('errors'):raise RuntimeError('Preflight errors retained: '+str(client['errors']))
   if client.get('complete'):break
  if launchpath.exists() and 'exit_code' in json.loads(launchpath.read_text()):raise RuntimeError('Preflight server exited')
  if time.monotonic()>deadline:raise TimeoutError('Preflight did not complete in30min')
  time.sleep(5)
 state['preflight_sha256']=hashlib.sha256(clientpath.read_bytes()).hexdigest();stop_pilot()
 state['active_stage']='full_a3b_comparisons';save();print('PREFLIGHT ACCEPTED; STARTING FRESH FULL MODEL SERVERS',flush=True)
 subprocess.run([sys.executable,str(CODE/'servegen_a3b_campaign.py'),'--include-arrivals'],cwd=ROOT,env={**os.environ,'LD_PRELOAD':''},check=True)
 state['complete']=json.loads((OUT/'summary.json').read_text())['complete'];assert state['complete'];state['active_stage']=None;state['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('A3B COMPLETE; HOST MAY START SEQUENTIAL K3 MATRIX',flush=True)
except BaseException as e:
 state['error']=repr(e);save();stop_pilot();raise
