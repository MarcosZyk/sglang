"""Select six ServeGen sequence-shape cases without consulting measured speedups."""
from pathlib import Path
import datetime,hashlib,importlib.util,json,math,os,random
assert Path('/.dockerenv').exists()
R=Path('/workspace');C=R/'research/kda_system';D=R/os.environ.get('AMX_MINIMAL_OUT','reports/kda_system/servegen_minimal_v2_20261110')
D.mkdir(exist_ok=False,parents=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
source=R/'reports/vlm_production_traces/servegen_requests.jsonl';summary=R/'reports/vlm_production_traces/servegen_workload_summary.json'
rows=sorted([json.loads(x) for x in source.read_text().splitlines()],key=lambda r:(r['total_input_tokens'],r['request_id']));rng=random.Random(20261110)
quantiles={name:rows[round((len(rows)-1)*q)] for name,q in [('short',.1),('median',.5),('tail',.99)]}
used={r['request_id'] for r in quantiles.values()};M=quantiles['median']['total_input_tokens']
hom_pool=[r for r in rows if r['total_input_tokens']==M and r['request_id'] not in used];hom=rng.sample(hom_pool,8);used.update(r['request_id'] for r in hom)
q25=rows[round((len(rows)-1)*.25)];used.add(q25['request_id'])
mid=rng.choice([r for r in rows if r['total_input_tokens']==M and r['request_id'] not in used]);used.add(mid['request_id'])
needed=4*M-quantiles['short']['total_input_tokens']-q25['total_input_tokens']-M
last=rng.choice([r for r in rows if r['total_input_tokens']==needed and r['request_id'] not in used]);ragged=[quantiles['short'],q25,mid,last]
assert sum(r['total_input_tokens'] for r in ragged)==sum(r['total_input_tokens'] for r in hom[:4])
groups=[('S_B1','input_length', [quantiles['short']]),('M_B1','input_length',[quantiles['median']]),('L_B1','input_length',[quantiles['tail']]),('M_B4_equal','batch_size',hom[:4]),('M_B8_equal','batch_size',hom),('M_B4_ragged','in_batch_length',ragged)]
# Public ServeGen releases token budgets, not the original prompt/image payloads.
# Preserve selected input budgets; use deterministic source-ID-specific TEXT replay.
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(str(R/'models/Kimi-Linear-48B-A3B-Instruct'),trust_remote_code=True,local_files_only=True)
prefix=tok.encode('<|im_system|>system<|im_middle|>You are a helpful assistant provided by Moonshot-AI.<|im_end|><|im_user|>user<|im_middle|>Read these engineering records.\n',add_special_tokens=False)
suffix=tok.encode('\nSummarize the records and explain their deployment implications.<|im_end|><|im_assistant|>assistant<|im_middle|>',add_special_tokens=False)
payload={};cases=[]
for cid,factor,samples in groups:
 names=[]
 for index,row in enumerate(samples):
  name=f"{cid}_source{row['request_id']}";L=row['total_input_tokens']
  paragraph=tok.encode(f"Record {row['request_id']}. CPU servers process inference requests. Matrix accelerators support attention layers and feed-forward networks. Each engineering record describes deployment capacity, queueing, and resource allocation.\n",add_special_tokens=False)
  fill=L-len(prefix)-len(suffix);assert fill>0
  ids=prefix+(paragraph*math.ceil(fill/len(paragraph)))[:fill]+suffix;assert len(ids)==L
  payload[name]=dict(request_id=name,input_ids=ids,input_tokens=L,output_tokens=128,prompt_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),source=row,source_output_tokens=row['output_tokens'],prompt_kind='Source-ID-specific deterministic text, original total input budget, controlled128-token output')
  names.append(name)
 lengths=[r['total_input_tokens'] for r in samples]
 cases.append(dict(case_id=cid,factor=factor,requests=names,lengths=lengths,batch_size=len(names),total_input_tokens=sum(lengths),max_over_min=max(lengths)/min(lengths),source_request_ids=[r['request_id'] for r in samples]))
oldplan=R/'reports/kda_system/servegen_minimal_20261110/plan.json'
assert cases==json.loads(oldplan.read_text())['cases'],'Source membership changed after first attempt'
# One retained1024/32 warmup per path, independent of the selected measured cases.
old=R/'reports/servegen_evaluation/a3b';oldpayload=json.loads((old/'requests.json').read_text());warm='pilot_L1024_O32_B1_r0';payload[warm]=oldpayload[warm];write(D/'payload.json',payload)
plugin=D/'plugin';plugin.mkdir()
for f in (C/'kimi_cpu_plugin_clean_diagnosis').glob('*.py'):
 text=f.read_text().replace('diagnosis_model_runtime_clean','full_revalidation_runtime')
 if f.name=='kda_runtime.py':
  assert text.count('record_core(dict(tokens=T,')==1;text=text.replace('record_core(dict(tokens=T,','record_core(dict(actual_variant=VARIANT,tokens=T,')
 if f.name=='sitecustomize.py':text=text.replace("sys.path.insert(0,'/workspace/research/kda_system')","sys.path.insert(0,'/workspace/research/kda_system')\n sys.path.insert(0,str(Path(__file__).parent))")
 (plugin/f.name).write_text(text)
text=(C/'full_revalidation_runtime.py').read_text();text=text.replace(" 'legacy_A':('baseline','off'),\n",'').replace(" 'legacy_B':('baseline','off'),\n",'')
oldline="  geometry['kda_calls']+=1\n";assert text.count(oldline)==1
text=text.replace(oldline,oldline+"  geometry['kda_core_ns']+=line['core_ns']\n  geometry['kda_prepare_ns']+=line['preparation_ns']\n")
text=text.replace("kda_calls=0,executed_cores={}","kda_calls=0,kda_core_ns=0,kda_prepare_ns=0,executed_cores={}")
text=text.replace('five frozen arms','three common-repair arms')
(plugin/'full_revalidation_runtime.py').write_text(text);(plugin/'resident_bridge_v3.py').write_bytes((C/'resident_bridge_v3.py').read_bytes())
labels=['fixed_A','fixed_B','fixed_optimized'];orders=[]
for rep in range(3):
 order=[];indices=list(range(len(cases)));rng.shuffle(indices)
 for index in indices:
  shift=(rep+index)%3
  for label in labels[shift:]+labels[:shift]:order.append(dict(case=cases[index]['case_id'],rep=rep,label=label))
 orders.append(order)
launch=json.loads((old/'c64_r0_baseline_a0_launch.json').read_text());sg=Path(importlib.util.find_spec('sglang').origin).parent
for rel,h in launch['sglang_source_sha256'].items():assert sha(sg/rel)==h,rel
for rel,h in launch['kernel_library_sha256'].items():assert sha(R/rel)==h,rel
validation=R/'reports/kda_system/bridge_diagnosis_20261109/resident_v3_module_validation.json';v=json.loads(validation.read_text());assert v['complete'] and v['source_sha256']==sha(C/'resident_bridge_v3.py')
files=[Path(__file__),C/'run_servegen_minimal.sh',C/'servegen_minimal_campaign.py',C/'servegen_minimal_analyze.py',C/'balanced_affinity.py',C/'sglang_adapter_optimality.py',C/'resident_bridge_v3.py',R/'.cache/affinity_probe/probe.so',R/'.cache/torch_extensions/kda_system/kda_system.so',R/'.cache/torch_extensions/kda_optimality/kda_optimality.so',source,summary,validation,D/'payload.json']+list(plugin.glob('*.py'))
launch['sglang_source_sha256']['srt/managers/tokenizer_manager.py']=sha(sg/'srt/managers/tokenizer_manager.py')
plan=dict(frozen_before_new_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=20261110,selection_basis='Global input-length p10/p50/p99 and exact median-length sample pool; identical aggregate input5144 for equal/ragged B4. Selection does not read old benchmark results. All source IDs and original input budgets retained.',source_revision=json.loads(summary.read_text())['revision'],source_rows=len(rows),cores=64,independent_server_processes=3,cases=cases,labels=labels,orders=orders,warmup_request=warm,expected_cohorts=54,expected_requests=171,controlled_output_tokens=128,submission='Single batch HTTP with nested input_ids, atomically dispatched as BatchTokenizedGenerateReqInput by the existing SGLang tokenizer manager; compare exact actual prefill/decode geometry across all three arms',common_repairs=['paused project standby','cleared LD_PRELOAD','verified actual worker affinity','resident_bridge_v3:CM convolution and adaptive norm','unchanged BF16/model/AMX settings'],only_measured_difference='kda_system C32/mode7 versus kda_optimality C32/mode7/tune7; both share all current compatibility/lifecycle fixes',original_command=launch['command'],sglang_source_sha256=launch['sglang_source_sha256'],model_revision='e1df551a447157d4658b573f9a695d57658590e9',hashes={str(f.relative_to(R)):sha(f) for f in files},scope='Minimal ServeGen-derived token-shape replay, not raw production requests or native image inference. Six length/batch/ragged cases; exact source input budgets, deterministic source-ID-specific text, fixed128 output to isolate input geometry. Complete48B-A3B SGLang inference; no old unrepaired baseline. Three fresh servers, rotated contemporaneous baseline A/A plus optimized. Main stage/resource profiling off; existing core clocks aggregated in lightweight geometry, with geometry on/off controls. Cold shape-specific scratch setup remains inside request latency unless covered by retained warmup; no caller-owned KDA-output or new scheduling candidate silently enabled.')
write(D/'plan.json',plan)
print('MINIMAL PLAN FROZEN',len(cases),'cases x3 servers x3 arms =54 cohorts;171 requests')
for c in cases:print(c['case_id'],c['lengths'],'sum',c['total_input_tokens'],'max/min',round(c['max_over_min'],3))
