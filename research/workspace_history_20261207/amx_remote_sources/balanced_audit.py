"""Audit the new primary grid, trained full-layer provenance and numerical gates."""
from pathlib import Path
import hashlib,json,math,statistics
assert Path('/.dockerenv').exists();root=Path('/workspace');r=root/'reports/kda_system';checks=[];observations=0;maxerr={}
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def check(name,b):assert b,name;checks.append(name)
def load(p):
 x=json.loads(p.read_text());check('complete '+str(p.relative_to(root)),x['complete']);return x
from balanced_affinity import cpus_for,DOMAINS
summary=load(r/'balanced_summary.json')
for path,digest in summary['input_hashes'].items():check('raw digest '+path,sha(root/path)==digest)
for name,worker,expected in [('head_shape','head_shape_worker.py',30),('complete_layer','complete_layer_worker.py',15),('complete_layer/positive','positive_layer_worker.py',15),('complete_layer/c64_confirm','c64_layer_worker.py',3)]:
 plan=load(r/name/'plan.json');manifest=load(r/name/'manifest.json');check(name+' process count',len(manifest['runs'])==len(plan['commands'])==expected);check(name+' frozen worker',sha(root/'research/kda_system'/worker)==plan['worker_source_sha256'])
 for cmd in plan['commands']:
  x=load(root/cmd['output']);check('worker source '+cmd['output'],x['worker_source_sha256']==plan['worker_source_sha256']);check('uniform preload '+cmd['output'],x['ld_preload']=='');a=x['affinity'];cores=x['cores'];check('exact core allocation '+cmd['output'],sorted(a['worker_cpus'])==sorted(cpus_for(cores)) and len(set(a['worker_cpus']))==cores and all(n==1 for n in a['worker_affinity_counts']));check('balanced physical domains '+cmd['output'],max(a['domain_counts'])-min(a['domain_counts'])<=1)
  for row in x['rows']:
   for name,t in row['variants'].items():
    check('positive windows '+cmd['output']+name,len(t['windows_ms'])==7 and all(math.isfinite(z) and z>0 for z in t['windows_ms']));check('actual median '+cmd['output']+name,statistics.median(t['windows_ms'])==t['median_ms']);observations+=7
   def numeric(z):
    if isinstance(z,dict):
     if 'normalized_rms' in z:
      check('kernel numerical '+cmd['output'],z['finite'] and math.isfinite(z['normalized_rms']) and z['normalized_rms']<.02);maxerr['kernel_nrms']=max(maxerr.get('kernel_nrms',0),z['normalized_rms'])
     else:
      for k,v in z.items():
       if isinstance(v,bool):check('state contract '+cmd['output']+k,v)
       else:numeric(v)
    elif isinstance(z,list):
     for v in z:numeric(v)
   numeric(row['checks'])
check('140 native grid cells',len([x for x in summary['head_shape_rows'] if x['case']!='replayed_decode_b4'])==140);check('160 total grid cells',len(summary['head_shape_rows'])==160);check('20 complete-layer workload/core cells',len(summary['complete_layer_rows'])==20)
w=load(r/'complete_layer/weights.json');check('trained extra weight digest',sha(root/w['path'])==w['sha256']);check('validated HTTP ranges',all(z['content_range'].startswith(f"bytes {z['lo']}-{z['hi']}/") for z in w['requests']));check('pinned K3 revision',w['revision']=='f831ab66814297da540d832a5235f8e904f29d06')
capture=load(r/'complete_layer/capture.json');validation=load(r/'complete_layer/validation.json');check('three complete-layer image inputs',len(capture['rows'])==3);check('four full-layer oracle cases',len(validation['rows'])==4);check('full layer implementation source',sha(root/'research/kda_system/complete_layer_impl.py')==validation['impl_sha256']);check('pinned decoder reference source',sha(r/'assets/modeling_kimi_linear.py')==validation['reference']['upstream_source_sha256'])
for rec in capture['rows']:check('new captured input '+rec['name'],sha(root/rec['path'])==rec['sha256'])
for rec in validation['rows']:check('full-layer oracle '+rec['name'],sha(root/rec['path'])==rec['sha256'])
check('three matched C64 layer repetitions',len(summary['c64_layer_confirmation'])==3)
check('five positive transfer/core cells',len(summary['positive_layer_rows'])==5)
positive=load(r/'complete_layer/positive_validation.json')
check('one posthoc positive image case',len(positive['rows'])==1 and positive['rows'][0]['name']=='four_requests')
for rec in positive['rows']:check('positive oracle hash',sha(root/rec['path'])==rec['sha256'])
followup=load(r/'complete_layer/positive/followup_plan.json')
for name,digest in followup['sources'].items():check('frozen followup source '+name,sha(root/'research/kda_system'/name)==digest)
for rec in validation['rows']+positive['rows']:
 if 'explicit_vs_upstream' in rec:
  e=rec['explicit_vs_upstream']
  check('exact pinned full-layer semantics '+rec['name'],all(z['finite'] and z['normalized_rms']==0 for z in [e['output'],e['block'],e['state']]+e['conv']))
for c in [32,96]:
 profile=load(r/'complete_layer'/f'profile_c{c}.json')
 check('diagnostic source '+str(c),sha(root/'research/kda_system/complete_layer_profile.py')==profile['source_sha256'])
 for row in profile['rows']:
  check('seven diagnostic windows',len(row['windows'])==7)
  for z in row['windows']:check('sequential phase total',all(v>0 and math.isfinite(v) for v in z.values()) and math.isclose(sum(v for k,v in z.items() if k!='whole_split_layer_ms'),z['whole_split_layer_ms'],abs_tol=1e-9))
check('one genuine decoder-layer scope','One genuine' in validation['scope'])
(r/'balanced_audit.json').write_text(json.dumps({'complete':True,'checks':checks,'check_count':len(checks),'timing_observations':observations,'processes':63,'c64_confirmation_processes':3,'primary_processes':45,'posthoc_processes':15,'max_normalized_rms':maxerr,'scope':'New primary balanced-core, local-head and genuine trained dense-layer evidence consistency; no full-model quality/SLO inference'},indent=2)+'\n');print('BALANCED AUDIT PASSED',len(checks),'checks;',observations,'observations',maxerr,flush=True)
