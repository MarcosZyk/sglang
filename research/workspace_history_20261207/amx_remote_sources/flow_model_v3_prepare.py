"""Freeze the minimal full-model flow validation. Run only inside Docker.

One model load, three temporal rounds, two retained ServeGen source-ID cases.
This script prepares files only. It does not load the model or compile kernels.
"""
from pathlib import Path
import ast,datetime,hashlib,importlib.util,json,os
assert Path('/.dockerenv').exists(), 'Preparation must run in Docker'
R=Path('/workspace');C=R/'research/kda_system'
D=R/os.environ.get('AMX_FLOW_MODEL_OUT','reports/kda_system/flow_model_v3_20261110')
OLD=R/'reports/kda_system/servegen_minimal_v2_20261110'
D.mkdir(exist_ok=True,parents=True)
assert not (D/'plan.json').exists() and not (D/'status.json').exists(), 'Use a fresh attempt directory'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
old=json.loads((OLD/'plan.json').read_text())
cases=[x for x in old['cases'] if x['case_id'] in ['M_B1','M_B4_ragged']]
assert [x['lengths'] for x in cases]==[[1286],[326,624,1286,2908]]
original=json.loads((OLD/'payload.json').read_text());payload={}
names=[name for case in cases for name in case['requests']]+[old['warmup_request']]
for name in names:
 q=dict(original[name]);q['output_tokens']=32
 q['prompt_kind']='Source-ID-specific deterministic text; original input budget; controlled32-token output'
 assert len(q['input_ids'])==q['input_tokens']
 if name!=old['warmup_request']:
  assert q['source']['total_input_tokens']==q['input_tokens']
  assert q['prompt_sha256']==hashlib.sha256(json.dumps(q['input_ids'],separators=(',',':')).encode()).hexdigest()
 payload[name]=q
write(D/'payload.json',payload)
plugin=D/'plugin';plugin.mkdir(exist_ok=False)
for name in ['sitecustomize.py','fp32_conv.py','resident_bridge_v3.py']:
 source=OLD/'plugin'/name
 assert sha(source)==old['hashes'][str(source.relative_to(R))], name+' old common bridge changed'
 (plugin/name).write_bytes(source.read_bytes())
(plugin/'kda_runtime.py').write_bytes((C/'flow_model_runtime.py').read_bytes())
(plugin/'full_revalidation_runtime.py').write_bytes((C/'flow_model_v3_hooks.py').read_bytes())
for f in plugin.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
# A completed operator correctness gate must identify the same frozen binary.
validation=R/'reports/kda_system/flow_exploration_20261110/final_validation.json'
checked=json.loads(validation.read_text());library=R/'.cache/torch_extensions/kda_flow/kda_flow.so'
assert checked['complete'] and checked['library_sha256']==sha(library)
confirm_plan=R/'reports/kda_system/flow_exploration_20261110/pool_confirm_plan.json'
cp=json.loads(confirm_plan.read_text())
assert cp['frozen_before_confirmation'] and cp['cases']==[2,3] and cp['workers']==8
for rel,h in cp['hashes'].items():assert sha(R/rel)==h,rel
confirmation=[]
confirm_files=[confirm_plan]
for rep in range(3):
 f=confirm_plan.with_name(f'pool_confirm_r{rep}.json');c=json.loads(f.read_text());confirm_files.append(f)
 assert c['complete'] and c['rep']==rep and c['cores']==64 and c['library_sha256']==sha(library) and c['preexisting_tids_all_alive']
 assert sorted(x['B'] for x in c['rows'])==[2,3]
 ratios=[]
 for row in c['rows']:
  assert row['bitwise'] and row['layers']==20 and row['H']==32 and row['D']==128
  v=row['variants'];ratios.append(dict(B=row['B'],core_ratio=(v['baseline_A']['median_core_ms']+v['baseline_B']['median_core_ms'])/2/v['pool8']['median_core_ms'],cycle_ratio=(v['baseline_A']['median_cycle_ms']+v['baseline_B']['median_cycle_ms'])/2/v['pool8']['median_cycle_ms']))
 confirmation.append(dict(rep=rep,file=str(f.relative_to(R)),sha256=sha(f),ratios=ratios,bitwise=True,preexisting_threads_preserved=True))
launch_receipts=[]
failed_source_plan=R/'reports/kda_system/flow_model_20261110/plan.json'
failed_plan=json.loads(failed_source_plan.read_text())
for rel,h in failed_plan['hashes'].items():
 if rel.startswith('reports/kda_system/flow_model_20261110/plugin/'):assert sha(R/rel)==h,rel
launch_files=[R/'reports/kda_system/flow_launch_diag_20261110/launch_init_probe.py',failed_source_plan]
for name in ['false_entry64','false_entry96','true_entry96_restore64']:
 f=R/'reports/kda_system/flow_launch_diag_20261110'/f'{name}.json';x=json.loads(f.read_text());launch_files.append(f)
 assert x['complete'] and not x['model_loaded'] and not x['service_started']
 if name.startswith('false'):
  assert x['entry_mask']==x['after_plugin_mask'] and x['parser_pre_sginit_ok'] and x['sginit_called'] and x['exact_binding']
 else:
  assert x['after_plugin_mask']==[8] and not x['parser_before_restore_ok'] and not x['parser_pre_sginit_ok'] and not x['sginit_called']
 launch_receipts.append(dict(file=str(f.relative_to(R)),sha256=sha(f),case=name,exact_binding=x['exact_binding'],parser_pre_sginit_ok=x['parser_pre_sginit_ok']))
sg=Path(importlib.util.find_spec('sglang').origin).parent
for rel,h in old['sglang_source_sha256'].items():assert sha(sg/rel)==h, rel
labels=['fixed_A','fixed_B','flow'];orders=[]
# Every case rotates A/A/flow through every ordinal position across the rounds.
for rep in range(3):
 order=[]
 for case in (cases if rep%2==0 else list(reversed(cases))):
  index=cases.index(case);shift=(rep+index)%3
  order.extend(dict(case=case['case_id'],rep=rep,label=label) for label in labels[shift:]+labels[:shift])
 orders.append(order)
files=[C/f for f in ['flow_model_v3_prepare.py','flow_model_v3_campaign.py','flow_model_v3_analyze.py','flow_model_runtime.py','flow_model_v3_hooks.py','balanced_affinity.py','sglang_adapter_optimality.py']]
files += [library,validation,R/'.cache/affinity_probe/probe.so',D/'payload.json',OLD/'plan.json',OLD/'payload.json',R/'reports/kimi_linear_e2e/model_receipt.json']
posthoc=R/'reports/kda_system/flow_model_v2_posthoc_20261110/analysis.json'
ph=json.loads(posthoc.read_text())
assert ph['posthoc_analysis_only'] and not ph['complete'] and not ph['source_campaign_complete'] and ph['completed_cohorts']==3 and ph['complete_pairs']==1
assert ph['output_checks'][0]['outputs_equal'] and ph['output_checks'][0]['execution_geometry_equal']
slot_validation=R/'reports/kda_system/flow_model_v2_posthoc_20261110/canonical_validation.json'
assert json.loads(slot_validation.read_text())['complete']
posthoc_files=[posthoc,slot_validation,R/'reports/kda_system/flow_model_v2_20261110/plan.json',R/'reports/kda_system/flow_model_v2_20261110/status.json',R/'reports/kda_system/flow_model_v2_20261110/geometry_r0.jsonl']
executor_probe=R/'.cache/torch_extensions/kda_executor_probe/kda_executor_probe.so'
files += list(plugin.glob('*.py'))+confirm_files+launch_files+posthoc_files+[executor_probe,C/'kda_executor_probe.cpp',C/'run_flow_model_v3.sh']
plan=dict(
 frozen_before_new_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 seed=20261110,cores=64,model_loads=1,temporal_rounds=3,
 independent_server_processes=1,cases=cases,labels=labels,orders=orders,
 expected_cohorts=18,expected_requests=45,controlled_output_tokens=32,
 warmup_request=old['warmup_request'],warmup_cohorts=3,warmups_separate=True,
 source_revision=old['source_revision'],model_revision=old['model_revision'],
 selection_basis='Retain prior frozen M_B1 and M_B4_ragged source samples and input IDs; choose no sample by new speedup. Preserve input lengths1286 and[326,624,1286,2908]. Output budgets controlled32.',
 submission='One batch HTTP request with nested input_ids, one release clock; compare actual per-forward geometry rather than assuming offered group size equals kernel batch.',
 original_command=old['original_command'],sglang_source_sha256=old['sglang_source_sha256'],
 common_repairs=old['common_repairs']+['explicit identical OMP_PLACES/PROC_BIND=false/WAIT_POLICY=PASSIVE; SGinit owns large-team binding','reference/live-padding/focused scratch and pre-touched fresh output'],
 only_measured_difference='KDA core scheduling policy: reference(32,7,31) versus validated flow dispatch. Shared FP32 gate/beta prep, persistent FP32 state semantics, input/output ownership and model code.',
 policy=dict(short='Only Torch64, all positive valid append lengths exactly1 and no append longer than1, actual active B1/2/3: dedicated pool8; B4: pool16. B>4 and append2–16 use reference.',
             prefill='Use balanced(32,7,31) only when max positive length>16, positive valid N*H>P and max length>=2*min positive length; otherwise reference.',
             rejected='No direct kda_flow.decode OpenMP small team, no pool32; B2/3 expansion is supported by held-out independent confirmation.'),
 slot_equivalence=dict(method='One per-cohort first-seen raw-to-canonical slot bijection fixed over all chronological forwards/20 layer calls; preserve raw slot IDs and invalid sentinel values; enforce independent live states and stable mapping, plus exact mode/token/B/length/prefix equality',posthoc_check=str(posthoc.relative_to(R)),posthoc_sha256=sha(posthoc),posthoc_campaign_complete=False),
 runtime_validity=dict(cold_probe='Existing kda_executor_probe.omp_mapping(64) from scheduler before warmup; no probe private pool',after_cohort='Controller reads original64 TIDs /proc/task/status after HTTP completion; all TIDs must stay alive on original singleton CPU; invalid rows cause abort and are not treated as improvements',probe_sha256=sha(executor_probe)),
 pool_setup='From the real scheduler caller after in-scheduler large-team affinity verification, construct and probe pools8/16 before retained warmups; save cold wall/constructor time, actual CPU/mask/TIDs. Pool initialization and warmups are excluded from main18 cohorts and reported separately.',
 instrumentation='Stage/resource profiling off. Existing KDA wrapper core/preparation clocks aggregated in per-forward geometry, plus two common wall-clock reads for model_forward_ns. Record core-level lengths/raw state indices/dispatch for all20 KDA layers. Cold actual64-team TID/CPU/mask mapping and HTTP-completion checks remain outside timed model forwards.',
 launch_repair=dict(common_to_all_arms=True,omp_proc_bind='false',omp_wait_policy='PASSIVE',explicit_places='Preserved for independent pool resource allocation',large_team_binding='SGinit plus actual in-scheduler64-worker probe',validated_plugin_plan_sha256=sha(failed_source_plan),why='Avoid Torch automatic master binding before multiprocessing spawn and cached libnuma parser initialization; late mask restore alone failed',validation=launch_receipts),
 decode_confirmation=dict(plan_sha256=sha(confirm_plan),scope='Three fresh held-out operator processes; B2/3, pool8,20 rotating layer states and real Torch64 sandwich; selection from prior sweep; not full-model timing',results=confirmation),
 hashes={str(f.relative_to(R)):sha(f) for f in files},
 scope='Complete Kimi-Linear-48B-A3B-Instruct SGLang CPU inference with one model load and three temporal repetitions, not three independent process repetitions. ServeGen supplies generated token budgets; payload is deterministic source-ID-specific proxy text, not original text/images. First shape-specific reference/bridge workspace setup remains in request latency unless covered by retained1024 warmup. All observed per-forward geometry modulo one fixed cohort-wide slot relabeling and generated token IDs must match between reference A/A and flow; raw absolute allocator slots are retained.')
write(D/'plan.json',plan)
print('FLOW MODEL PLAN FROZEN: one load;18 measured cohorts;45 requests;O32',flush=True)
for case in cases:print(case['case_id'],case['lengths'],flush=True)
