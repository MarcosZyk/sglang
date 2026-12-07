"""v10 lifecycle provenance; delegates snapshot/cleanup to unchanged strict v4 helper."""
from pathlib import Path
import argparse,datetime,hashlib,json,subprocess,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');C=R/'research/kda_system';helper=C/'flow_model_ipc_lifecycle.py'
p=argparse.ArgumentParser();p.add_argument('--freeze-plan');p.add_argument('rest',nargs=argparse.REMAINDER)
args,unknown=p.parse_known_args()
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
if args.freeze_plan:
 d=R/args.freeze_plan;assert d.is_relative_to(R)
 target=d/'ipc_lifecycle_plan.json';assert not target.exists()
 files=[Path(__file__),helper,C/'flow_model_v10_lock_guard.py',C/'flow_model_v10_campaign.py',C/'run_flow_model_v10.sh',d/'plan.json',d/'shm_before.json']
 record=dict(frozen_before_model_timing=True,version='v10',model_plan_sha256=sha(d/'plan.json'),
             scope='Unchanged strict private IPC delta cleanup after own server/controller termination; historical objects retained. Cleanup failures/any retries are recorded separately and never labeled original success.',
             hashes={str(x.relative_to(R)):sha(x) for x in files})
 target.write_text(json.dumps(record,indent=2)+'\n')
 print('V10 IPC LIFECYCLE PLAN FROZEN',flush=True)
else:
 forwarded=sys.argv[1:]
 if '--clean-delta' in forwarded:
  assert '--attempt' in forwarded
  attempt=R/forwarded[forwarded.index('--attempt')+1]
  frozen=json.loads((attempt/'ipc_lifecycle_plan.json').read_text())
  assert frozen['frozen_before_model_timing'] and frozen['version']=='v10'
  for rel,h in frozen['hashes'].items():assert sha(R/rel)==h, 'IPC frozen dependency changed: '+rel
  from flow_model_v10_lock_guard import validate_external_guard
  plan=json.loads((attempt/'plan.json').read_text())
  validate_external_guard(attempt,plan['hashes']['research/kda_system/flow_model_v10_lock_guard.py'])
 result=subprocess.run([sys.executable,str(helper)]+forwarded,cwd=R,capture_output=True,text=True)
 sys.stdout.write(result.stdout);sys.stderr.write(result.stderr)
 if result.returncode:
  if '--attempt' in forwarded:
   attempt=R/forwarded[forwarded.index('--attempt')+1]
   target=attempt/'ipc_cleanup_failure.json'
   runs=json.loads(target.read_text()).get('runs',[]) if target.exists() else []
   runs.append(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),returncode=result.returncode,
                    command=[str(helper.relative_to(R))]+forwarded,stdout=result.stdout,stderr=result.stderr,
                    unchanged_strict_helper_sha256=sha(helper),v10_wrapper_sha256=sha(Path(__file__)),
                    scope='Failed original strict invocation; retry requires a separate recorded invocation. No failed PID IDs are inferred if helper did not emit them.'))
   target.write_text(json.dumps(dict(runs=runs),indent=2)+'\n')
 raise SystemExit(result.returncode)
