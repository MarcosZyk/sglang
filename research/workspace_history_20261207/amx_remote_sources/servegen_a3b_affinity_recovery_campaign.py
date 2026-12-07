"""Sequential, resumable full-model campaign. Preserved services are never touched."""
from pathlib import Path
import argparse, datetime, fcntl, hashlib, json, os, random, signal, subprocess, sys, time, urllib.request
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');CODE=ROOT/'research/kda_system';OUT=ROOT/'reports/servegen_evaluation/a3b';GLOBAL=OUT.parent
p=argparse.ArgumentParser();p.add_argument('--include-arrivals',action='store_true');p.add_argument('--cores',default='64,32,48,80,96');p.add_argument('--reps',default='0,1,2');a=p.parse_args()
lock=(GLOBAL/'.pipeline.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
plan_sha=hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest();env=os.environ.copy();env['LD_PRELOAD']='';state=dict(complete=False,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),plan_sha256=plan_sha,configs=[],active=None,include_arrivals=a.include_arrivals)
cores=[int(x) for x in a.cores.split(',')];reps=[int(x) for x in a.reps.split(',')];assert set(cores)<={32,48,64,80,96} and set(reps)<={0,1,2}
def save():
 p=OUT/'campaign_status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(state,indent=2)+'\n');t.replace(p)
def done(c,r,v,stage):
 for p in OUT.glob('*_'+stage+'.json'):
  try:j=json.loads(p.read_text())
  except json.JSONDecodeError:continue
  if j.get('complete') and j.get('stage')==stage and j.get('cores')==c and j.get('rep')==r and j.get('variant')==v and j.get('plan_sha256')==plan_sha:return p
 return None
def report():subprocess.run([sys.executable,str(CODE/'servegen_a3b_report.py')],cwd=ROOT,env=env,check=True)
server=None
def interrupted(signum,frame):raise KeyboardInterrupt('Campaign interrupted; clean up benchmark server')
signal.signal(signal.SIGTERM,interrupted)
try:
 for phase in (['compute','arrivals'] if a.include_arrivals else ['compute']):
  phase_cores=cores if phase=='compute' else ([64] if 64 in cores else [])
  for c in phase_cores:
   for r in reps:
    for v in (['baseline','optimized'] if r%2==0 else ['optimized','baseline']):
     stages=['main' if c==64 else 'scaling'] if phase=='compute' else ['arrivals']
     needed=[s for s in stages if not done(c,r,v,s)]
     if not needed:
       existing=done(c,r,v,stages[0]);state['configs'].append(dict(cores=c,rep=r,variant=v,tag=existing.name.removesuffix('_'+stages[0]+'.json'),stages=stages,reused=True));save();print('VERIFIED COMPLETE',c,r,v,flush=True);continue
     # Each retry gets a fresh receipt; partial attempts stay visible and unaggregated.
     stem=f'c{c}_r{r}_{v}';attempt=0
     while (OUT/f'{stem}_a{attempt}_launch.json').exists():attempt+=1
     tag=f'{stem}_a{attempt}';state['active']=dict(cores=c,rep=r,variant=v,tag=tag,stages=needed);save()
     print('A3B CAMPAIGN START',tag,needed,flush=True)
     with (OUT/(tag+'_launcher.log')).open('w') as log:
      server=subprocess.Popen([sys.executable,str(CODE/'servegen_a3b_affinity_recovery_launch.py'),'--cores',str(c),'--variant',v,'--tag',tag],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
      for stage in needed:
       with (OUT/(tag+'_'+stage+'.log')).open('w') as client_log:
        subprocess.run([sys.executable,str(CODE/'servegen_a3b_client.py'),'--tag',tag,'--stage',stage,'--rep',str(r),'--wait'],cwd=ROOT,env=env,stdout=client_log,stderr=subprocess.STDOUT,check=True)
       assert done(c,r,v,stage);report()
      server.terminate()
      try:server.wait(timeout=30)
      except subprocess.TimeoutExpired:
       launch=json.loads((OUT/(tag+'_launch.json')).read_text())
       try:os.killpg(launch['pid'],signal.SIGKILL)
       except ProcessLookupError:pass
       server.kill();server.wait()
      server=None
     # Ensure port and old scheduler processes drain before the next variant.
     for _ in range(30):
      try:
       with urllib.request.urlopen('http://127.0.0.1:30000/health',timeout=1):pass
      except Exception:break
      time.sleep(1)
     else:raise RuntimeError('Old benchmark server still answers; next launch would be ambiguous')
     state['configs'].append(dict(cores=c,rep=r,variant=v,tag=tag,stages=needed));state['active']=None;save()
 state['complete']=True;state['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();report();print('A3B CAMPAIGN COMPLETE',flush=True)
except BaseException as e:
 state['error']=repr(e);state['active']=state.get('active');save()
 if server and server.poll() is None:
  server.terminate()
  try:server.wait(timeout=30)
  except subprocess.TimeoutExpired:
   active=state['active'];launch=json.loads((OUT/(active['tag']+'_launch.json')).read_text())
   try:os.killpg(launch['pid'],signal.SIGKILL)
   except ProcessLookupError:pass
   server.kill();server.wait()
 raise
