"""Freeze ServeGen evaluation memberships and source bytes before new timing."""
from pathlib import Path
import collections, datetime, hashlib, json, math, os, random
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace'); OUT=ROOT/'reports/servegen_evaluation'; OUT.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'reports/vlm_production_traces'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=[json.loads(s) for s in (SRC/'servegen_requests.jsonl').read_text().splitlines()]
pilot=json.loads((SRC/'pilot_cases.json').read_text())['rows']; summary=json.loads((SRC/'servegen_workload_summary.json').read_text())
classes=['text_heavy','mixed','image_heavy']; rng=random.Random(20261107)
# Nine natural requests selected by the preceding study, before any new timing.
cases=[]
for r in pilot:cases.append(dict(case_id=r['pilot_id'],family='natural_quantiles',requests=[r],lengths=[r['total_input_tokens']],heads=96))
# Chronological, equal membership between implementations. B is requests, not images.
for cls in classes:
 candidates=[r for r in rows if r['category']==cls and 3600<=r['timestamp_s']<7200]
 assert len(candidates)>=8
 for b in [2,4]:
  group=candidates[:b]
  cases.append(dict(case_id=f'{cls}_B{b}',family='natural_batch',requests=group,lengths=[r['total_input_tokens'] for r in group],heads=96))
stream=[r for r in rows if r['timestamp_s']>=3600][:128];assert len(stream)==128
for b in [4,8]:cases.append(dict(case_id=f'mixed_clients_B{b}',family='heterogeneous_batch',requests=stream[:b],lengths=[r['total_input_tokens'] for r in stream[:b]],heads=96))
# Hold aggregate work fixed to isolate request state/task supply.
for b in [1,2,4,8]:cases.append(dict(case_id=f'fixed_total4096_B{b}',family='controlled_request_partition',requests=[],lengths=[4096//b]*b,heads=96))
for h in [24,48]:cases.append(dict(case_id=f'mixed_p90_H{h}',family='controlled_heads',requests=[next(r for r in pilot if r['pilot_id']=='mixed_p90')],lengths=[3937],heads=h))
# Same tensors at each L: class labels must not be credited with kernel changes.
for l in [512,2048,8192]:cases.append(dict(case_id=f'same_length_L{l}',family='controlled_modality_invariance',requests=[],lengths=[l],heads=96,composition_labels=[.1,.5,.9]))
# A class-balanced, length-stratified pool for later service replay; not natural proportions.
stratified=[]
for cls in classes:
 items=[r for r in rows if r['category']==cls]
 items.sort(key=lambda r:(r['total_input_tokens'],r['request_id']))
 for lo,hi in [(0,.5),(.5,.9),(.9,1)]:
  pool=items[int(lo*len(items)):int(hi*len(items))];stratified.extend(rng.sample(pool,8))
plan=dict(schema_version=1,complete=True,frozen_before_new_timing=True,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_revision=summary['revision'],source_sha256=sha(SRC/'servegen_requests.jsonl'),source_summary_sha256=sha(SRC/'servegen_workload_summary.json'),seed=20261107,cores=[32,48,64,80,96],fresh_processes=3,windows=5,min_window_ms=25,max_calls_per_window=8,cases=cases,payload_requests=pilot,chronological_stream=stream,stratified_requests=stratified,
 classifications=dict(image_involved='num_images>0 and total_image_tokens>0',rho='I/(T+I)',text_heavy='rho<=0.2',mixed='0.2<rho<0.8',image_heavy='rho>=0.8',sensitivity_thresholds=[.1,.2,.3]),
 source_roles=dict(natural='unchanged upstream reconstruction',controlled='separate factorial controls; not production frequencies',native='K3 processor counts recomputed from deterministic surrogate pixels; text is surrogate content'),
 operator_variants=dict(core=['earlier_C32_mode7','optimized_C32_mode7_tune7'],outgoing=['materialized_C64_V128_flags17','generic_lean_C64_V128_flags16','paired_C64_V128_flags28','frozen_model_flags28','matched_frozen_model_flags16']),
 service_protocol=dict(arrivals='chronological source interarrival ratios preserved, scaled; do not resample times as Poisson',batch_caps=[1,2,4,8],load_multipliers=[.25,.5,.75,1,1.25],prefix_cache='disabled; original source has no session/prefix identity',measure=['arrival','queue','batch membership','preprocess','vision','projection','KDA','complete layer','prefill completion','TPOT if full model','E2E if full model','throughput','p50/p95/p99','censored requests'],slo='absolute threshold sweep; no production SLO asserted'),
 boundaries=['ServeGen is production-derived generated requests, not raw invocations or original pixels/prompts.','Qwen2.5-VL source model has softmax attention, not KDA.','Surrogate pixels are sized to approximate source token budgets; this does not recover source resolution.','K3 full trained vision + complete dense layer0 is a subgraph, not complete VLM generation or SGLang scheduling.','Complete Kimi-Linear48B SGLang replay is a separate text-only structural serving control.','Public text support ends at 4242; 128K/256K are controlled stress, never natural ServeGen.'])
path=OUT/'plan.json'
if path.exists():
 old=json.loads(path.read_text());
 for key in ['cases','source_sha256','seed']:assert old[key]==plan[key],key
 print('Frozen plan already verified')
else:path.write_text(json.dumps(plan,indent=2)+'\n')
print('PLAN',len(cases),'operator shapes;',len(stratified),'stratified requests;',len(stream),'chronological arrivals;',sha(path),flush=True)
