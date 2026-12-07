"""Serialized follow-up and paper refresh after the frozen timing campaign."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,shutil,subprocess,sys,time
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/cpu_resources_20261109';F=R/'reports/kda_system/experiment_followup_20261106';ph=hashlib.sha256((F/'next_plan.json').read_bytes()).hexdigest()
status=dict(complete=False,pid=os.getpid(),active='waiting_frozen_campaign',plan_sha256=ph,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
def save():
 t=O/'post_status.tmp';t.write_text(json.dumps(status,indent=2)+'\n');t.replace(O/'post_status.json')
def run(name,*args):
 status['active']=name;save()
 with (O/(name+'.log')).open('w') as log:subprocess.run([sys.executable,str(R/'research/kda_system'/name),*args],check=True,stdout=log,stderr=subprocess.STDOUT)
save()
try:
 deadline=time.monotonic()+1800
 while True:
  s=json.loads((F/'next_campaign_status.json').read_text());assert s['plan_sha256']==ph
  if s.get('error'):raise RuntimeError('Prior timing campaign failed: '+s['error'])
  if s.get('complete'):break
  assert time.monotonic()<deadline,'Waiting deadline exceeded; no build or new timings started'
  time.sleep(30)
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  run('analyze_cpu_resources.py')
  run('build_cpu_cache_reuse.py')
  run('validate_cpu_cache_reuse.py')
  run('cache_reuse_campaign.py','--freeze')
 run('cache_reuse_campaign.py')
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  run('analyze_cpu_resources.py')
  status['active']='paper_cache_model_compile';save()
  paper=R/'paper';backup=O/'paper_before_cache_model';backup.mkdir(exist_ok=True)
  for f in ['main.tex','main.pdf']:shutil.copy2(paper/f,backup/f)
  (paper/'main.tex').write_text((paper/'main.source.tex').read_text())
  env={**os.environ,'LD_PRELOAD':'','TEXINPUTS':str(paper/'style')+':','BIBINPUTS':str(paper/'style')+':' }
  with (O/'paper_compile.log').open('w') as log:
   for _ in range(2):subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],cwd=paper,env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
  status['paper_pdf_sha256']=hashlib.sha256((paper/'main.pdf').read_bytes()).hexdigest()
 status['complete']=True;status['active']=None;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();print('RESOURCE FOLLOW-UP AND PAPER REFRESH COMPLETE',flush=True)
except BaseException as e:
 status['error']=repr(e);status['failed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();raise
