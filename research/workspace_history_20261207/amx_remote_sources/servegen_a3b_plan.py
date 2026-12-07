"""Freeze complete-model TEXT replay independently of the K3 multimodal plan."""
from pathlib import Path
import collections, datetime, hashlib, json, math, random
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation/a3b';OUT.mkdir(parents=True,exist_ok=True)
old=ROOT/'reports/servegen_evaluation/plan.json';source=ROOT/'reports/vlm_production_traces/servegen_requests.jsonl'
p=json.loads(old.read_text());rows=[json.loads(s) for s in source.read_text().splitlines()]
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(ROOT/'models/Kimi-Linear-48B-A3B-Instruct'),trust_remote_code=True,local_files_only=True)
prefix=tok.encode('<|im_system|>system<|im_middle|>You are a helpful assistant provided by Moonshot-AI.<|im_end|><|im_user|>user<|im_middle|>Read these engineering records.\n',add_special_tokens=False)
paragraph=tok.encode('CPU servers process inference requests. Matrix accelerators support attention layers and feed-forward networks. Each engineering record describes deployment capacity, queueing, and resource allocation.\n',add_special_tokens=False)
payloads={}
def request(name,length,output,source_row=None):
 suffix=tok.encode('\nSummarize the records and explain their deployment implications.<|im_end|><|im_assistant|>assistant<|im_middle|>',add_special_tokens=False)
 fill=length-len(prefix)-len(suffix)
 if fill<0:
  ids=(paragraph*math.ceil(length/len(paragraph)))[:length];prompt_kind='Unformatted short structural token replay'
 else:
  ids=prefix+(paragraph*math.ceil(fill/len(paragraph)))[:fill]+suffix;prompt_kind='Formatted deterministic surrogate text'
 assert len(ids)==length and output>0 and length+output<=262144
 payloads[name]=dict(request_id=name,input_ids=ids,input_tokens=length,output_tokens=output,prompt_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),source=source_row,prompt_kind=prompt_kind)
 return name
cases=[]
for c in p['cases']:
 if c['family']!='natural_quantiles':continue
 r=c['requests'][0];name='geometry_'+c['case_id'];req=request(name,r['total_input_tokens'],r['output_tokens'],r)
 cases.append(dict(case_id=name,family='source_token_geometry_text_replay',requests=[req],source_category=r['category'],source_rho=r['image_fraction']))
text=[r for r in rows if r['num_images']==0];text.sort(key=lambda r:(r['text_tokens'],r['request_id']))
assert text,'Retain real text-only source memberships as distinct cases'
for label,q in [('p50',.5),('p90',.9),('p99',.99)]:
 r=text[round((len(text)-1)*q)];name='source_pure_text_'+label;req=request(name,r['text_tokens'],r['output_tokens'],r)
 cases.append(dict(case_id=name,family='source_pure_text',requests=[req],source_category='pure_text',source_rho=0.0))
for b in [1,2,4,8]:
 name=f'fixed_length2048_output128_B{b}';reqs=[request(name+f'_r{i}',2048,128) for i in range(b)]
 cases.append(dict(case_id=name,family='controlled_simultaneous_requests',requests=reqs,source_category=None,source_rho=None))
for output in [32,512,1024]:
 name=f'controlled_L4096_O{output}';cases.append(dict(case_id=name,family='controlled_output_length',requests=[request(name,4096,output)],source_category=None,source_rho=None))
for length in [16384,131072]:
 name=f'controlled_L{length}_O512';cases.append(dict(case_id=name,family='controlled_long_text',requests=[request(name,length,512)],source_category=None,source_rho=None))
pilot=[]
for length,output,b in [(1024,32,1),(4096,32,1),(512,16,4)]:
 name=f'pilot_L{length}_O{output}_B{b}';pilot.append(dict(case_id=name,family='diagnostic_pilot',requests=[request(name+f'_r{i}',length,output) for i in range(b)]))
stream=[]
for r in p['chronological_stream'][:32]:
 name=f'arrival_{r["request_id"]}';request(name,r['total_input_tokens'],r['output_tokens'],r);stream.append(dict(request=name,timestamp_s=r['timestamp_s']))
plan=dict(schema_version=1,complete=True,frozen_before_a3b_comparison=True,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),model='moonshotai/Kimi-Linear-48B-A3B-Instruct',model_revision='e1df551a447157d4658b573f9a695d57658590e9',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),k3_plan_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),cores=[32,48,64,80,96],fresh_server_processes=3,variants=['baseline','optimized'],cases=cases,pilot_cases=pilot,scaling_cases=['fixed_length2048_output128_B4','controlled_L4096_O512'],chronological_stream=stream,arrival_load_multipliers=[.5,1,2],arrival_reference='Fixed once from baseline64 rep0 calibration on first four chronological requests, then reused for every variant and replicate',server_max_running_requests=8,seed=20261108,output_policy='temperature=0; ignore_eos=True forces source/control output budget. Capacity replay, not natural stop-length or answer-quality evaluation',timing='Warmup outside timing. One measured case per fresh server; three independently restarted servers per variant. Pilot has two within-process repetitions and remains diagnostic.',boundaries=['A3B is text-only. Geometry replay replaces source image-token work with deterministic TEXT tokens; source composition labels describe memberships, not VLM model inputs.','Native K3 image-involved evidence is separately measured at complete-layer/operator boundaries.','Public ServeGen requests are reconstructed from production-derived distributions, not original prompts/pixels.','16K and128K inputs and output-length/fixed-batch controls are controlled workloads, not natural ServeGen.','Simultaneous HTTP requests are offered cohorts, not proof they execute in one scheduler batch. Server max-running=8 is fixed; actual batch membership must come from scheduler diagnostics.','32-request empirical tail quantiles are descriptive; no stable production SLO claim. No timeout or failed request is silently discarded.'])
path=OUT/'plan.json';payloadpath=OUT/'requests.json'
if path.exists():
 existing=json.loads(path.read_text());assert all(existing[k]==plan[k] for k in ['cases','pilot_cases','chronological_stream','source_sha256','seed'])
 assert json.loads(payloadpath.read_text())==payloads
 print('Verified frozen A3B plan')
else:
 payloadpath.write_text(json.dumps(payloads,separators=(',',':'))+'\n');plan['requests_sha256']=hashlib.sha256(payloadpath.read_bytes()).hexdigest();path.write_text(json.dumps(plan,indent=2)+'\n')
print('A3B PLAN',len(cases),'main cases;',len(stream),'chronological requests;',len(text),'pure-text source requests;',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
