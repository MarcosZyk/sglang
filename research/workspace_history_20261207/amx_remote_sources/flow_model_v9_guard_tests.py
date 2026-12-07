"""CPU30 prelaunch guard protocol tests; no model or standby-state mutation."""
from pathlib import Path
import argparse,fcntl,hashlib,json,os,subprocess,sys,time,uuid
R=Path('/workspace');C=R/'research/kda_system';GUARD=C/'flow_model_v9_lock_guard.py';LOCK=R/'reports/servegen_evaluation/.pipeline.lock'
ap=argparse.ArgumentParser();ap.add_argument('--static-only',action='store_true');args=ap.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
runtime=C/'flow_model_v9_runtime.py';hooks=C/'flow_model_v9_hooks.py'
assert sha(runtime)==sha(C/'flow_model_v8_runtime.py') and sha(hooks)==sha(C/'flow_model_v8_hooks.py')
wrapper=(C/'run_flow_model_v9.sh').read_text();campaign=(C/'flow_model_v9_campaign.py').read_text();ipc=(C/'flow_model_v9_ipc.py').read_text()
main=wrapper[wrapper.index('# Acquire a persistent'):]
assert main.index('lock_guard.py start')<main.index('flow_model_v9_prepare.py')<main.index('receipt service_before.json')<main.index('docker pause')
cleanup=wrapper[wrapper.index('cleanup() {'):wrapper.index('trap cleanup EXIT')]
assert cleanup.index('--clean-delta')<cleanup.index('docker unpause')<cleanup.index('receipt service_restoration.json')<cleanup.index('lock_guard.py release')
assert 'with externally_guarded(D,guard_hash)' in campaign and 'fcntl.flock(' not in campaign
assert ipc.index("if '--clean-delta' in forwarded:")<ipc.index("for rel,h in frozen['hashes'].items()")<ipc.index('result=subprocess.run')
subprocess.run(['bash','-n',str(C/'run_flow_model_v9.sh')],check=True)
if args.static_only:
 print('V9 GUARD STATIC SOURCE ORDER PASSED',flush=True);raise SystemExit(0)
from flow_model_v9_lock_guard import validate_external_guard,externally_guarded
D=R/'reports/kda_system'/('v9_guard_test_'+uuid.uuid4().hex)
D.mkdir();rows=[]
def call(action,d,ok=True,phase=None):
 cmd=[sys.executable,str(GUARD),action,'--attempt',str(d)]
 if phase:cmd+=['--phase',phase]
 x=subprocess.run(cmd,cwd=R,capture_output=True,text=True,timeout=20)
 if ok:assert x.returncode==0,(cmd,x.stdout,x.stderr)
 else:assert x.returncode!=0,(cmd,'Unexpected success')
 return x
def contention(expect_blocked):
 code="import fcntl,sys;from pathlib import Path;f=Path(sys.argv[1]).open('a+');\ntry:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError:raise SystemExit(73)\nelse:fcntl.flock(f,fcntl.LOCK_UN)"
 x=subprocess.run([sys.executable,'-c',code,str(LOCK)],cwd=R,capture_output=True,text=True,timeout=5)
 assert x.returncode==(73 if expect_blocked else 0),(x.returncode,x.stderr)
 return x.returncode
active=None
try:
 call('start',D);active=D;r=validate_external_guard(D,sha(GUARD))
 rows.append(dict(check='start_live_same_uid',guard_pid=r['pid'],passed=True))
 for phase in ['before_snapshot','standby_pause','model_active','model_returned','IPC_cleanup','service_restoration','after_closeout']:
  call('validate',D,phase=phase);contention(True)
  rows.append(dict(check='contender_blocked_'+phase,passed=True))
 with externally_guarded(D,sha(GUARD)):
  contention(True);assert validate_external_guard(D)['pid']==r['pid']
 rows.append(dict(check='external_campaign_handoff_no_second_flock',passed=True))
 p=D/'lock_guard/ready.json';original=p.read_text()
 for field,value in [('uid',os.getuid()+1),('start_ticks',r['start_ticks']+1),('helper_sha256','0'*64),('pid',99999999),('lock_fd',999999)]:
  altered=json.loads(original);altered[field]=value;p.write_text(json.dumps(altered)+'\n')
  try:validate_external_guard(D)
  except (AssertionError,OSError,RuntimeError,PermissionError):rows.append(dict(check='reject_'+field,passed=True))
  else:raise AssertionError('Bad ready field accepted:'+field)
  finally:p.write_text(original)
 contention(True)
 secondary=D/'secondary';call('start',secondary,ok=False);contention(True)
 rows.append(dict(check='second_guard_rejected_primary_stays_locked',passed=True))
 call('release',D);active=None;contention(False)
 ended=json.loads((D/'lock_guard/released.json').read_text());assert ended['complete'] and ended['explicit_FIFO_release']
 rows.append(dict(check='FIFO_release_after_all_closeout_phases',passed=True))
 try:validate_external_guard(D)
 except (AssertionError,OSError,RuntimeError,PermissionError):rows.append(dict(check='released_stale_ready_rejected',passed=True))
 else:raise AssertionError('Released ready still accepted')
 interrupted=D/'interrupted';call('start',interrupted);active=interrupted
 r2=validate_external_guard(interrupted);contention(True);os.kill(r2['pid'],15)
 deadline=time.monotonic()+10
 while not (interrupted/'lock_guard/released.json').exists():
  assert time.monotonic()<deadline;time.sleep(.05)
 fail=json.loads((interrupted/'lock_guard/released.json').read_text());assert not fail['complete'] and not fail['explicit_FIFO_release']
 active=None;contention(False)
 rows.append(dict(check='own_guard_signal_failure_releases_lock_with_failed_receipt',passed=True))
 result=dict(complete=True,guard_source_sha256=sha(GUARD),test_source_sha256=sha(Path(__file__)),wrapper_sha256=sha(C/'run_flow_model_v9.sh'),campaign_sha256=sha(C/'flow_model_v9_campaign.py'),ipc_sha256=sha(C/'flow_model_v9_ipc.py'),through_closeout_contention=True,same_uid_identity_gates=True,externally_held_campaign_handoff=True,own_guard_failure_cleanup=True,simulated_lifecycle=True,timing_claims=False,scope='Real FIFO/flock/process contention at CPU30 through simulated snapshot/pause/model/IPC/restoration phases. No Docker standby manipulation, model launch or numerical benchmark.',directory=str(D.relative_to(R)),checks=rows)
 p=R/'reports/kda_system/flow_model_v9_20261110_GUARD_CHECKS.json';p.write_text(json.dumps(result,indent=2)+'\n')
 print('V9 GUARD CHECKS COMPLETE:',len(rows),'checks; no model or standby state changed',flush=True)
finally:
 if active is not None:
  try:call('release',active)
  except Exception:
   ready=active/'lock_guard/ready.json'
   if ready.exists():
    r=json.loads(ready.read_text())
    try:os.kill(r['pid'],15)
    except ProcessLookupError:pass
