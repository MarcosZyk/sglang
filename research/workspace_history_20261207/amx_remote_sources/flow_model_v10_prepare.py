"""Freeze isolated v8 four-arm model sources and protocol; no model or timing."""
from pathlib import Path
import ast,copy,datetime,hashlib,importlib.util,json,os,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');C=R/'research/kda_system'
D=R/os.environ.get('AMX_FLOW_MODEL_OUT','reports/kda_system/flow_model_v10_20261110')
OLD=R/'reports/kda_system/flow_model_v6_20261110'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
source=json.loads((OLD/'plan.json').read_text())
assert json.loads((OLD/'AUDIT.json').read_text())['complete']
assert source['expected_cohorts']==18 and source['model_loads']==1
assert [x['lengths'] for x in source['cases']]==[[1286],[326,624,1286,2908]]
for name,h in source['hashes'].items():assert sha(R/name)==h,name
stage=R/'reports/kda_system/preparation_materialization_20261110'
proof=json.loads((stage/'analysis.json').read_text())
assert proof['complete'] and proof['processes']==3 and proof['timed_calls']==1080 and proof['windows']==36
for name,h in proof['hashes'].items():assert sha(R/name)==h,name
for name,h in proof['source_raw_sha256'].items():
 assert sha(stage/name)==h and json.loads((stage/name).read_text())['complete']
check_file=R/'reports/kda_system/flow_model_v10_20261110_SOURCE_CHECKS.json'
checks=json.loads(check_file.read_text());assert checks['complete']
assert checks['runtime_sha256']==sha(C/'flow_model_v10_runtime.py') and checks['hooks_sha256']==sha(C/'flow_model_v10_hooks.py')
assert sha(C/'flow_model_v10_hooks.py')==sha(C/'flow_model_v9_hooks.py')
assert any(x.get('actual_branch')=='softplus' for x in checks['existing_library_checks'])
guard_checks=R/'reports/kda_system/flow_model_v10_20261110_GUARD_CHECKS.json'
guard_proof=json.loads(guard_checks.read_text());assert guard_proof['complete'] and guard_proof['through_closeout_contention'] and guard_proof['same_uid_identity_gates']
assert guard_proof['guard_source_sha256']==sha(C/'flow_model_v10_lock_guard.py')
for name,h in checks['source_hashes'].items():assert sha(R/name)==h,name
if (D/'plan.json').exists():
 assert not (D/'status.json').exists(),'Use a fresh attempt after any model execution'
 frozen=json.loads((D/'plan.json').read_text())
 assert frozen['version']=='v10_actual_softplus_guarded_four_arm' and frozen['expected_cohorts']==24
 for name,h in frozen['hashes'].items():assert sha(R/name)==h,name
 print('V10 existing prepared plan accepted; all frozen sources match; no model started',flush=True)
 raise SystemExit(0)
D.mkdir(exist_ok=True,parents=True);assert not (D/'status.json').exists()
write(D/'payload.json',json.loads((OLD/'payload.json').read_text()))
plugin=D/'plugin';plugin.mkdir(exist_ok=False)
for name in ['sitecustomize.py','fp32_conv.py','resident_bridge_v3.py']:(plugin/name).write_bytes((OLD/'plugin'/name).read_bytes())
(plugin/'kda_runtime.py').write_bytes((C/'flow_model_v10_runtime.py').read_bytes())
(plugin/'full_revalidation_runtime.py').write_bytes((C/'flow_model_v10_hooks.py').read_bytes())
for p in plugin.glob('*.py'):ast.parse(p.read_text(),filename=str(p))
sg=Path(importlib.util.find_spec('sglang').origin).parent
for name,h in source['sglang_source_sha256'].items():assert sha(sg/name)==h,name
names=['flow_model_v10_prepare.py','flow_model_v10_campaign.py','flow_model_v10_analyze.py','flow_model_v10_runtime.py','flow_model_v10_hooks.py','flow_model_v10_ipc.py','flow_model_v10_source_checks.py','flow_model_v10_lock_guard.py','flow_model_v10_guard_tests.py','run_flow_model_v10.sh','balanced_affinity.py','sglang_adapter_optimality.py','flow_model_ipc_lifecycle.py']
files=[C/name for name in names]+list(plugin.glob('*.py'))+[D/'payload.json',OLD/'plan.json',OLD/'AUDIT.json',check_file,guard_checks,stage/'analysis.json',stage/'REPORT.md',R/'reports/kimi_linear_e2e/model_receipt.json']
files += [R/name for name in proof['hashes']]+[stage/name for name in proof['source_raw_sha256']]
files += [R/'.cache/torch_extensions/kda_flow/kda_flow.so',R/'.cache/torch_extensions/kda_caller_probe_20261110/kda_caller_probe_20261110.so',R/'.cache/torch_extensions/kda_executor_probe/kda_executor_probe.so']
labels=['fixed_A','fixed_B','materialization','flow'];orders=[]
for rep in range(3):
 order=[]
 case_order=['M_B1','M_B4_ragged'] if rep%2==0 else ['M_B4_ragged','M_B1']
 for index,case in enumerate(case_order):
  offset=(rep+index)%4;arm_order=labels[offset:]+labels[:offset]
  order.extend(dict(case=case,label=label) for label in arm_order)
 orders.append(order)
plan=copy.deepcopy(source)
plan.pop('post_main_capture',None);plan.pop('caller_confirmation',None)
plan.update(version='v10_actual_softplus_guarded_four_arm',frozen_before_new_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 labels=labels,orders=orders,model_loads=1,temporal_rounds=3,independent_server_processes=1,expected_cohorts=24,expected_requests=60,warmup_cohorts=4,
 source_v6_plan_sha256=sha(OLD/'plan.json'),source_v9_rejected_actual_branch_plan_sha256=sha(R/'reports/kda_system/flow_model_v9_20261110/plan.json'),
 source_v8_rejected_prelaunch_plan_sha256=sha(R/'reports/kda_system/flow_model_v8_20261110/plan.json'),
 external_guard=dict(protocol='Same-UID detached FIFO guard holds shared pipeline flock before preparation/standby snapshot/pause through IPC cleanup/service restoration/audit. Campaign validates live guard PID/start-time/command/ready/helper hashes and lock-FD, confirms lock unavailable, and does not acquire a second flock.',prelaunch_test_sha256=sha(guard_checks),ipc_cleanup='Verify frozen lifecycle snapshot/helper/guard/wrapper/model-plan hashes immediately before unchanged strict own-delta cleanup.'),hashes={str(p.relative_to(R)):sha(p) for p in files},
 only_measured_difference='Four explicit arms: A/A original actual softplus-gate preparation plus reference core; materialization owned-workspace in-place softplus-gate plus reference core; flow same materialization plus model-confirmed B1 caller8 and balanced ragged prefill. No caller B2/B3/B4 dispatch.',
 policy=dict(decode='Caller8 only64 threads,H32,D128,exactly one valid length1 sequence/slot; all other decode reference.',prefill='Existing balanced whole-head guard: positive max length>16, active*H>threads, max>=2*min; reference otherwise.',preparation='Candidate owns FP32 working storage from BF16 cast or FP32 clone. Actual softplus branch: optional bias add_, aten.softplus.out into owned gate, torch.mul(-factor,gate,out=gate), preserving reference operand/sign order. Bounded-sigmoid branch also supported; activated input without A_log uses original fallback. Pre-main four-warmup receipt must prove actual softplus branch and applied owned-storage intervention before timing.'),
 comparison_definitions=[dict(name='materialization_vs_baseline',baseline='mean(fixed_A,fixed_B)',candidate='materialization',question='Preparation intervention with reference core fixed'),dict(name='flow_vs_materialization',baseline='materialization',candidate='flow',question='Core scheduling contribution with materialization preparation fixed'),dict(name='flow_vs_baseline',baseline='mean(fixed_A,fixed_B)',candidate='flow',question='Combined transfer')],
 pool_setup='Only caller8,7 background TIDs; logical0 same scheduler caller. Original64 OMP TIDs and singleton masks must remain unchanged throughout.',
 instrumentation='Both arms save preparation/core/post-inner-return timestamps,20 ordered call records, common raw-gate dtype/shape/stride and ownership metadata. No stage/rusage/schedstat profiling. All expensive numerical comparisons are in separate post-main diagnostics.',
 warm_branch_gate=dict(expected='softplus',before_main=True,after_warmups=4,expected_calls=2560,require='Actual A_log/dt_bias present, lower_bound=None, beta raw and materialization applied for candidate arms.'),
 numerical_diagnostics=dict(cohorts=2,cases=['M_B1','M_B4_ragged'],label='flow',output_tokens=2,expected_forwards=5,expected_ordered_calls=100,timing_claims=False,main_accounting_separate=True,checks='Original and materialized activated gate/beta bitwise; isolated cloned FP32 state/reference core before actual state-writing core; actual output/full state pool bits; all caller input tensors unchanged; generated2 equal to baseline main prefix and stable canonical geometry. No operand serialization/capture.'),
 main_accounting=dict(cohorts=24,requests=60,warmups=4,main_plus_warm_runtime_checks=28,numerical_cohorts=2,numerical_runtime_checks=2),
 runtime_validity=dict(cold_probe='Original64 OpenMP TID/CPU/mask plus caller8 logical0 scheduler and7 independent background TIDs',after_cohort='Original64 and7 background workers alive with unchanged masks:28 main/warm and2 separate diagnostic checks'),
 scope='Complete Kimi-Linear-48B-A3B-Instruct SGLang CPU inference; one model load and three temporal rounds. ServeGen source IDs and token budgets with deterministic proxy text. Four-arm comparison isolates owned-storage gate materialization and confirmed B1 decode/balanced-ragged scheduling. Raw absolute slots and stable canonical geometry retained;100 bitwise model-operand checks in separate two O2 diagnostic cohorts. Timed core, preparation, return tail, wrapper and model forward remain distinct.')
write(D/'plan.json',plan)
print('V10 plan prepared:24 main cohorts/60 requests +4 warmups +2 untimed O2 numerical cohorts; no model started',flush=True)
