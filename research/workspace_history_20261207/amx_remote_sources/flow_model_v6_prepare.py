"""Prepare isolated v6 caller-participation model campaign; no model/run/build."""
from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json,os
assert Path('/.dockerenv').exists()
R=Path('/workspace');C=R/'research/kda_system'
D=R/os.environ.get('AMX_FLOW_MODEL_OUT','reports/kda_system/flow_model_v6_20261110')
OLD=R/'reports/kda_system/flow_model_v4_20261110'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
old=json.loads((OLD/'plan.json').read_text())
assert old['expected_cohorts']==18 and old['warmup_cohorts']==3
for rel,h in old['hashes'].items():assert sha(R/rel)==h,rel
assert json.loads((OLD/'AUDIT.json').read_text())['complete']
assert [x['lengths'] for x in old['cases']]==[[1286],[326,624,1286,2908]]
caller=R/'.cache/torch_extensions/kda_caller_probe_20261110/kda_caller_probe_20261110.so'
expected='8c3d9152050540395520591e2fc1d7ddde997be77a55a774b6196de3d1e8dea8'
assert sha(caller)==expected
operator=R/'reports/kda_system/caller_participation_20261110'
validation=json.loads((operator/'validation.json').read_text())
assert validation['complete'] and validation['library_sha256']==expected
assert all(x['all_arms_bitwise'] and x['live_output_owned'] for x in validation['checks'])
assert validation['wrong_caller_rejected_before_state_write'] and validation['invalid_slots_rejected']
build=json.loads((operator/'build.json').read_text())
assert build['complete'] and build['source_audit']['decoder_math_validation_output_source_equal']
assert build['source_audit']['normalization_source_equal']
for rel,h in build['hashes'].items():assert sha(R/rel)==h,rel
# No model launch is permitted before three fresh caller controls complete.
confirm=[]
worker=C/'caller_participation/worker.py';worker_sha=sha(worker)
assert validation['worker_source_sha256']==worker_sha and validation['primary_sha256']==sha(R/'.cache/torch_extensions/kda_flow/kda_flow.so')
confirm_plans=[];fresh_callers=[]
for rep in range(3):
 file=operator/f'caller_r{rep}.json';record=json.loads(file.read_text())
 frozen_plan=operator/f'caller_r{rep}_plan.json'
 assert record['complete'],f'Caller confirmation r{rep} is not complete'
 assert record['rep']==rep and record['cores']==64
 assert record['library_sha256']==expected and record['primary_sha256']==sha(R/'.cache/torch_extensions/kda_flow/kda_flow.so')
 assert record['worker_source_sha256']==worker_sha and record['plan_sha256']==sha(frozen_plan)
 assert len(record['rows'])==4 and {(r['B'],r['condition']['idle_ms']) for r in record['rows']}=={(1,0),(1,20),(4,0),(4,20)}
 assert all(r['bitwise'] and r['H']==32 and r['D']==128 and r['layers']==20 for r in record['rows'])
 team=record['original_omp_team'];after=record['original_omp_team_after']
 assert len(team)==len(after)==64 and [row[0] for row in team]==list(range(64))
 assert [row[2] for row in team]==sorted(record['affinity']['requested_order'])
 assert all(row[3]==1 and row[4]==64 for row in team)
 assert all(r['alive'] and r['valid'] and r['mask']==str(r['expected_cpu']) for r in after)
 assert [(r['worker'],r['tid'],r['expected_cpu']) for r in after]==[(r[0],r[1],r[2]) for r in team]
 fresh_callers.append(team[0][1])
 for width in (8,16):
  mapped=record['pool_mapping'][f'clone_caller_W{width}']
  assert mapped[0][4]==team[0][1] and mapped[0][2]==record['caller_cpu0']==team[0][2]
  assert len(mapped)==width and all(row[1]==row[2] and row[3]==1 for row in mapped)
 confirm_plans.append(frozen_plan)
 confirm.append(dict(rep=rep,path=str(file.relative_to(R)),sha256=sha(file),plan_sha256=sha(frozen_plan),
                     worker_source_sha256=worker_sha,all_four_rows_bitwise=True,actual_sgascending_team_verified=True))
assert len(set(fresh_callers))==3,'Three independent caller processes required'
fresh_audit=operator/'CPU0_FRESH_CONFIRMATION_AUDIT.json'
audit=json.loads(fresh_audit.read_text())
assert audit['source_records']==[f'caller_r{rep}.json' for rep in range(3)]
assert len(audit['summaries'])==len(audit['identity'])==3
for rep,summary in enumerate(audit['summaries']):
 assert summary['rep']==rep and summary['complete'] and summary['original_omp_valid']
 assert summary['worker_sha']==worker_sha and summary['library_sha']==expected
 assert summary['primary_sha']==sha(R/'.cache/torch_extensions/kda_flow/kda_flow.so')
 assert len(summary['rows'])==4 and {(r['B'],r['condition']) for r in summary['rows']}=={(1,'idle_0ms'),(1,'idle_20ms'),(4,'idle_0ms'),(4,'idle_20ms')}
 assert all(r['bitwise'] and len(r['windows'])==3 for r in summary['rows'])
 identity=audit['identity'][rep]
 assert identity['rep']==rep and identity['caller_tid']==fresh_callers[rep]
 assert identity['caller_cpu']==8 and identity['caller_same_W8'] and identity['caller_same_W16']
 assert identity['primary_distinct_W8'] and identity['primary_distinct_W16']
assert len(audit['combined'])==4 and {(r['B'],r['condition']) for r in audit['combined']}=={(1,'idle_0ms'),(1,'idle_20ms'),(4,'idle_0ms'),(4,'idle_20ms')}
# B4 stress directions are intentionally mixed; correctness/provenance gates do
# not turn the separately recorded performance audit into a promised gain.
D.mkdir(parents=True,exist_ok=True)
assert not (D/'plan.json').exists() and not (D/'status.json').exists(),'Use a fresh v6 attempt'
write(D/'payload.json',json.loads((OLD/'payload.json').read_text()))
plugin=D/'plugin';plugin.mkdir(exist_ok=False)
for name in ['sitecustomize.py','fp32_conv.py','resident_bridge_v3.py']:
 source=OLD/'plugin'/name
 assert sha(source)==old['hashes'][str(source.relative_to(R))]
 (plugin/name).write_bytes(source.read_bytes())
(plugin/'kda_runtime.py').write_bytes((C/'flow_model_v6_runtime.py').read_bytes())
(plugin/'full_revalidation_runtime.py').write_bytes((C/'flow_model_v6_hooks.py').read_bytes())
(plugin/'flow_b4_decode_capture.py').write_bytes((C/'flow_b4_decode_capture.py').read_bytes())
for f in plugin.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
sg=Path(importlib.util.find_spec('sglang').origin).parent
for rel,h in old['sglang_source_sha256'].items():assert sha(sg/rel)==h,rel
files=[C/f for f in ['flow_model_v6_prepare.py','flow_model_v6_campaign.py','flow_model_v6_analyze.py','flow_model_v6_runtime.py','flow_model_v6_hooks.py','flow_model_v6_ipc.py','flow_b4_decode_capture.py','run_flow_model_v6.sh','balanced_affinity.py','sglang_adapter_optimality.py','flow_model_ipc_lifecycle.py']]
files += list(plugin.glob('*.py'))+[D/'payload.json',OLD/'plan.json',OLD/'AUDIT.json',OLD/'payload.json',operator/'validation.json',operator/'build.json',caller,R/'.cache/torch_extensions/kda_flow/kda_flow.so',R/'.cache/torch_extensions/kda_executor_probe/kda_executor_probe.so',R/'reports/kimi_linear_e2e/model_receipt.json']
files += [R/x['path'] for x in confirm]+confirm_plans+[worker,fresh_audit]
if (operator/'RUNTIME_LINKAGE.json').exists():files.append(operator/'RUNTIME_LINKAGE.json')
plan=copy.deepcopy(old)
plan.update(frozen_before_new_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),version='v6_caller_confirmation',
 source_v4_plan_sha256=sha(OLD/'plan.json'),hashes={str(f.relative_to(R)):sha(f) for f in files},
 policy=dict(short='Torch64 and all valid positive append lengths exactly1, no append longer than1: actual B1/2/3 caller-participating8; B4 caller16 as a model-context transfer trial. Reference otherwise; final opt-in B4 policy uses reference if model results are not stably positive.',
             prefill=old['policy']['prefill'],rejected='No clone-all/old-pool five-arm model grid; operator controls establish their comparison boundary separately. No pool32 or nested/small OpenMP team.'),
 only_measured_difference='Shared exact KDA numerical/preparation/model paths; baseline is frozen primary reference; flow dispatches to the separately compiled caller-participating decode library and the frozen balanced prefill. Primary/clone code-generation boundary remains explicit.',
 pool_setup='From actual scheduler caller, load both frozen libraries and construct ONLY caller8/16 (7/15 background workers). Logical0 must be the same model caller TID/CPU/mask; preserve original OpenMP64 team identities.',
 instrumentation='Stage/resource profiling off. All arms save20 ordered core call records with actual preparation_begin/core_begin/core_end/post-implementation-return wall timestamps and directly derived adjacent inter-core gaps. Metadata appends occur after core end. Main timers include the common instrumentation; post-main capture timings are discarded.',
 caller_confirmation=dict(library_sha256=expected,source_audit=build['source_audit'],fresh_processes=confirm,acceptance='Root reviewed all three fresh caller controls. B4 caller16 remains an explicitly unvalidated model-context transfer trial because standalone stress ratios versus reference are mixed; retain negative model results and choose B4 reference if not stably positive.'),
 post_main_capture=dict(expected_cohorts=1,case='M_B4_ragged',label='flow',baseline='latest main M_B4_ragged fixed_A',output_tokens=32,main_accounting_separate=True,expected_diagnostic_runtime_checks=1,timing_claims=False,selected='First actual pure B4 mode2/T4 decode forward;20 ordered pre-call states/operands only',pending='Scheduler seals after full124 post-prefill decode tokens; controller finalizes all generated IDs and full canonical trajectory. No extra forward/watcher thread.'),
 main_accounting=dict(cohorts=18,requests=45,warmups=3,main_plus_warm_runtime_checks=21),
 runtime_validity=dict(cold_probe='Original64 OpenMP TID/CPU/mask; caller8/16 row0 equals scheduler caller;7/15 independent background TIDs',after_cohort='Original64 OMP and all22 caller background TIDs/masks retained;21 main+warm checks and1 separate diagnostic check'),
 scope=old['scope']+' v6 adds exact caller-participation decode integration; separate diagnostic capture supplies operands without latency claims. One model load/three temporal rounds, no cross-process model significance claim.')
write(D/'plan.json',plan)
print('V6 PLAN PREPARED: main18 + warm3 + capture1 separate; no model started',flush=True)
