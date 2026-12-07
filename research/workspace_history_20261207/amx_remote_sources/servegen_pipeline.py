"""Resumable sequential evaluation pipeline, with honest completed receipts."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,subprocess,sys,time
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation';CODE=ROOT/'research/kda_system'
from servegen_scope import SCOPE_SHA256,case_ids
# Also detect an already-running older pipeline that predates this lock.
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit() or int(proc.name)==os.getpid():continue
 try:cmd=(proc/'cmdline').read_bytes().split(b'\x00')
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 if any(arg.endswith(b'/servegen_pipeline.py') or arg==b'servegen_pipeline.py' for arg in cmd):raise RuntimeError('A ServeGen pipeline is already active; do not run timing processes concurrently.')
import fcntl
_lock=(OUT/'.pipeline.lock').open('a');fcntl.flock(_lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
p=argparse.ArgumentParser();p.add_argument('--wait-capture',action='store_true');a=p.parse_args();env=os.environ.copy();env['LD_PRELOAD']=''
state=dict(complete=False,compact_scope_sha256=SCOPE_SHA256,started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),stages=[],plan_sha256=hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest(),script_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CODE.glob('servegen_*.py'))})
def save():
 temp=OUT/'pipeline_status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(OUT/'pipeline_status.json')
def completed(path):
 if not path.exists():return False
 try:return json.loads(path.read_text()).get('complete',False)
 except json.JSONDecodeError:return False

def run(stage,script,args=(),receipt=None):
 if receipt and completed(OUT/receipt):print('VERIFIED COMPLETE',stage,flush=True);return
 state['active_stage']=stage;save();print('PIPELINE START',stage,flush=True)
 with (OUT/(stage+'.log')).open('w') as f:subprocess.run([sys.executable,str(CODE/script),*args],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
 if receipt:assert completed(OUT/receipt),receipt
 state['stages'].append(dict(stage=stage,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));save();print('PIPELINE DONE',stage,flush=True)
def report():
 plot_env=env.copy();plot_env['PYTHONPATH']=str(ROOT/'.cache/vlm_trace_plot_packages');subprocess.run([sys.executable,str(CODE/'servegen_eval_report.py')],env=plot_env,cwd=ROOT,check=True)
try:
 if a.wait_capture:
  state['active_stage']='waiting_existing_capture';save()
  while not completed(OUT/'native_capture.json'):time.sleep(10)
 else:run('native_capture','servegen_native_capture.py',receipt='native_capture.json')
 run('native_validate','servegen_native_validate.py',receipt='native_validation.json')
 run('layer_c64_r0','servegen_layer_worker.py',['--cores','64','--rep','0','--cases',','.join(case_ids('layer'))],receipt='layer_c64_r0.json');report()
 # Serving integration is now the complete A3B SGLang model. The archived
 # queued-layer prototype is supplementary and is not a required campaign.
 for stage in ['kernel','grid','layer']:
  run('campaign_'+stage,'servegen_eval_run.py',['--stage',stage]);report()
 state['k3_campaign_complete']=True;state['a3b_complete']=completed(OUT/'a3b/summary.json')
 state['complete']=completed(OUT/'summary.json');state['active_stage']=None;state['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
 print('ALL SERVEGEN CAMPAIGNS COMPLETE' if state['complete'] else 'K3 MATRIX COMPLETE; A3B FULL-MODEL MATRIX STILL REQUIRED',flush=True)
except Exception as e:
 state['error']=repr(e);state['failed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save();raise
