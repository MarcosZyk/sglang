from pathlib import Path
import json,hashlib,subprocess,os,importlib.metadata,datetime,re,math
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system';checks=[]
def check(name,condition):
 assert condition,name;checks.append({'name':name,'pass':True})
def load(path):
 x=json.loads(path.read_text());check('complete '+str(path.relative_to(root)),x.get('complete',False));return x
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
for name in ['run_manifest','native_run_manifest','post_manifest','scaling_manifest','summary','scaling_summary','metrics','correctness','serving_semantics','native_traces','long_history','phase_profile','gemm_throughput']:load(r/(name+'.json'))
plan=json.loads((r/'plan.json').read_text());eq=load(r/'source_equivalence.json');old=(r/'source_measured.cpp').read_text();new=(root/'research/kda_system/kda_system.cpp').read_text();check('comment-only source correction',old.replace(eq['old_string'],eq['new_string'])==new);check('measured source hash',sha(r/'source_measured.cpp')==eq['old_sha256']);check('freeze source known',plan['source_sha256'] in {eq['old_sha256'],eq['new_sha256']});check('published source hash',sha(root/'research/kda_system/kda_system.cpp')==eq['new_sha256']);allowed={eq['old_sha256'],eq['new_sha256']}
build=load(r/'build.json');check('measured binary unchanged',sha(root/'.cache/torch_extensions/kda_system/kda_system.so')==build['binary_sha256']);check('build source known',build['source_sha256'] in allowed)
correct=load(r/'correctness.json');check('155 independent mathematical checks',len(correct['checks'])==155);check('duplicate rejected before mutation',correct['duplicate_rejected_before_mutation']);check('correctness source known',correct['source_sha256'] in allowed)
for i,row in enumerate(correct['checks']):
 for name,v in row.items():
  if isinstance(v,dict) and 'normalized_rms' in v:check(f'oracle {i} {name}',v['finite'] and v['close'] and math.isfinite(v['normalized_rms']) and v['normalized_rms']<=.02)
 for name in ['alias','untouched']:
  if name in row:check(f'state contract {i} {name}',row[name])
serving=load(r/'serving_semantics.json');check('33 installed-wrapper/continuation checks',len(serving['checks'])==33);check('wrapper source known',serving['source_sha256'] in allowed)
for i,row in enumerate(serving['checks']):
 for name,v in row.items():
  if isinstance(v,dict) and 'normalized_rms' in v:check(f'wrapper numerical {i} {name}',v['finite'] and math.isfinite(v['normalized_rms']) and v['normalized_rms']<=.02)
 for name in ['untouched','bitwise_equal_prefix','unchanged']:
  if name in row:check(f'wrapper contract {i} {name}',row[name])
clone=load(root/'reports/kda_amx/2026-11-03/build.json')
check('cloning control source',sha(root/'research/prototypes/kda_cpu_poc.cpp')==clone['source_sha256'])
check('cloning control binary',sha(root/'.cache/torch_extensions/kda_cpu_poc/kda_cpu_poc.so')==clone['binary_sha256'])
count=0;observations=0
for group,threads_list in [('trial',[16,64]),('native',[1,4,16,32,64]),('controls16',[16,64])]:
 for threads in threads_list:
  for rep in range(3):
   for isa in ['default','avx512']:
    path=r/f'{group}_{isa}_t{threads}_r{rep}.json';x=load(path);count+=1
    if 'source_sha256' in x:check('known source '+path.name,x['source_sha256'] in allowed)
    for row in x['rows']:
     for name,values in row['variants'].items():
      check('finite positive latency '+path.name+name,math.isfinite(values['median_ms']) and values['median_ms']>0 and len(values['windows_ms'])==7 and all(math.isfinite(z) and z>0 for z in values['windows_ms']));observations+=len(values['windows_ms'])
     for name,values in row['parity'].items():
      if group=='controls16':check('control parity '+path.name+name,all(z<.02 for z in (values.values() if isinstance(values,dict) else [values])))
      else:check('parity '+path.name+name,all(z['finite'] and z['normalized_rms']<=.02 and z.get('close',True) for z in values.values()))
check('54 controlled processes',count==54)
weights=load(r/'assets/selected_weights.json')
for record in weights['records']:check('selected weight hash '+record['shard'],sha(root/record['path'])==record['sha256'])
license=load(r/'assets/cpu_license_retrieval.json');check('Apache baseline attribution',license['license']=='Apache-2.0')
for rec in license['records']:check('upstream license hash '+rec['name'],sha(root/'research/kda_system'/(rec['name']+'.kimi-k3-in-c'))==rec['sha256'])
for isa in ['default','avx512']:
 x=load(r/('isa_'+isa)/'probe.json');tile=sum(z['tdpbf16ps'] for z in x['records']);vec=sum(z['vdpbf16ps'] for z in x['records']);check('ISA proof '+isa,tile>0 if isa=='default' else tile==0 and vec>0)
quality=load(r/'native_traces.json')
for row in quality['rows']:
 check('native trace hash '+row['name'],sha(root/row['trace_path'])==row['trace_sha256']);check('native numerical gate '+row['name'],all(v['finite'] and v['normalized_rms']<.02 for v in row['quality'].values()))
text=subprocess.check_output(['pdftotext',str(root/'paper/main.pdf'),'-'],text=True);check('compiled manuscript',len(text)>20000);check('no measurement placeholders','Measurements in progress' not in text and 'Layout draft only' not in text and 'AUTHORERR' not in text and 'Under review by' not in text and 'pending' not in (root/'paper/generated/macros.tex').read_text());log=(root/'paper/main.log').read_text();check('resolved citations',not re.search(r'Citation .* undefined|There were undefined references|Undefined control sequence',log))
arch=load(r/'architecture_characterization.json')
check('architecture uses existing measurements',arch['new_timing_measurements'] is False)
for path,digest in arch['input_hashes'].items():
 check('architecture input hash '+path,sha(root/path)==digest)
summary=json.loads((r/'summary.json').read_text());profile=json.loads((r/'phase_profile.json').read_text())
for group in arch['same_amx_native']:
 rows=[x for x in summary['native'] if x['threads']==group['threads']]
 check('architecture seven cases '+str(group['threads']),len(rows)==group['native_cases']==7)
 for key,metric in [('outgoing_materialized_over_direct_gm','layout_speedup'),('core_materialized_over_canonical_gm','canonical_core_vs_materialized')]:
  expected=math.exp(sum(math.log(x[metric]) for x in rows)/len(rows))
  check('architecture aggregate '+str(group['threads'])+' '+key,math.isclose(group[key],expected,rel_tol=1e-12))
for row in arch['direct_phase_accounting']:
 ns=next(x['summed_worker_ns'] for x in profile['rows'] if x['threads']==row['threads'] and x['mode']==0)
 check('architecture phase total '+str(row['threads']),math.isclose(sum(row['fractions'].values()),1,abs_tol=1e-12))
 check('architecture preparation fraction '+str(row['threads']),math.isclose(row['preparation_fraction'],(ns['weighted_operand']+ns['delta_pack'])/sum(ns.values()),rel_tol=1e-12))
check('architecture citations present',all(k in (root/'paper/references.bib').read_text() for k in ['{chorus,','{infamax,','{intel_amx,']))
check('architecture fulltext limit explicit','InfAMAX' in text and 'full text' in text)
check('manuscript no overflow',not re.search(r'Overfull \\hbox|Overfull \\vbox',log))
tp=load(r/'tp/summary.json');tpplan=load(r/'tp/plan.json');tpmanifest=load(r/'tp/manifest.json');tpcapture=load(r/'tp/capture.json')
check('TP 36 controlled groups',tp['trial_group_count']==len(tpmanifest['runs'])==36)
check('TP 108 rank processes',tp['rank_process_count']==108)
check('TP worker matches frozen source',sha(root/'research/kda_system/tp_worker.py')==tpplan['worker_source_sha256']==tpmanifest['worker_source_sha256'])
for path,digest in tp['input_hashes'].items():
 check('TP raw input hash '+path,sha(root/path)==digest)
 x=load(root/path)
 check('TP frozen worker '+path,x['worker_source_sha256']==tpplan['worker_source_sha256'])
 check('TP measured kernel source '+path,x['kernel_source_sha256']==eq['new_sha256'])
 check('TP loopback scope '+path,x['backend']=='gloo' and x['socket_interface']=='lo')
for row in tpcapture['rows']:
 check('TP captured gate hash '+row['name'],sha(root/row['output_gate_path'])==row['output_gate_sha256'])
 check('TP original trace hash '+row['name'],sha(root/row['native_trace_path'])==row['native_trace_sha256'])
 check('TP trained input equivalence '+row['name'],all(row['input_bitwise_checks'].values()))
for metric,error in tp['max_normalized_rms'].items():
 check('TP numerical max '+metric,math.isfinite(error) and error<.02)
check('TP published full result set',len(tp['rows'])==30 and len(tp['aggregates'])==6)
check('TP single-host scope explicit','single-host' in tp['scope'].lower() and 'multi-node' in tp['scope'])
balanced=load(r/'balanced_audit.json')
check('63 new balanced/layer processes',balanced['processes']==63)
check('question-oriented primary manuscript',all(v in text for v in ['Q1:', 'Q2:', 'Q3:', 'Q4:', 'Q5:', 'CPU envelope', 'Core-controls', 'Layer-controls']))
presentation=load(r/'presentation_audit.json')
check('presentation audit matches compiled manuscript',presentation['pdf_sha256']==sha(root/'paper/main.pdf'))
check('presentation uses all original process ratios',presentation['verified_process_ratios']==480 and presentation['new_primary_timing_measurements'] is False)
check('main text and figures within eight pages',presentation['page_map']['Complete serving validation remains open.']<=8 and all(presentation['page_map'][f'Figure {i}.']<=8 for i in presentation['main_figure_numbers']))
latency=load(r/'latency_audit.json')
check('raw latency exports verified',latency['exact_primary_windows']==73227 and latency['exact_primary_medians']==10461)
check('30 diagnostic processes separate from 63 primary/followup processes',latency['separate_diagnostic_processes']==30 and latency['separate_plain_diagnostic_observations']==14400)
for path,digest in latency['hashes'].items():check('current latency artifact '+path,sha(root/path)==digest)
# Record selected package/tool versions without exposing arbitrary environment values.
packages={}
for name in ['torch','transformers','numpy','Pillow','safetensors','sglang-cpu']:
 try:packages[name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:packages[name]='not found'
env={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'docker':True,'affinity':sorted(os.sched_getaffinity(0)),'packages':packages,'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],'lscpu':json.loads(subprocess.check_output(['lscpu','-J'],text=True)),'note':'Container affinity is not host isolation; no host frequency/GRUB changes. Docker image/limits are in docker_environment.json.'};(r/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
files=[]
for base in [root/'research/kda_system',root/'paper',r]:
 for p in sorted(base.rglob('*')):
  if p.is_file() and p.suffix in ['.py','.cpp','.c','.inc','.md','.json','.csv','.tex','.bib','.sty','.bst','.pdf','.png','.svg','.asm'] and p.name not in ['final_audit.json','artifact_hashes.json'] and '__pycache__' not in p.parts:files.append({'path':str(p.relative_to(root)),'sha256':sha(p),'bytes':p.stat().st_size})
for rel in ['research/build_kda_cpu_poc.py','research/prototypes/kda_cpu_poc.cpp','reports/kda_amx/2026-11-03/build.json']:
 p=root/rel;files.append({'path':rel,'sha256':sha(p),'bytes':p.stat().st_size})
(r/'artifact_hashes.json').write_text(json.dumps({'complete':True,'files':files},indent=2)+'\n');(r/'final_audit.json').write_text(json.dumps({'complete':True,'checks':checks,'processes':count,'new_benchmark_processes':balanced['processes'],'tp_rank_processes':tp['rank_process_count'],'timing_observations':observations,'hashed_files':len(files),'scope':'Artifact consistency, source equivalence, numerical gates, provenance and manuscript completeness; not full-model quality/acceptance validation'},indent=2)+'\n');print('AUDIT PASSED',len(checks),'checks;',observations,'timing observations;',len(files),'hashed artifacts')
