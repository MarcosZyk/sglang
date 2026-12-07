"""Audit new evidence, unchanged frozen choices, manuscript numbers and assets.
Complements the original campaign's audits; never refits or reruns benchmarks.
"""
from pathlib import Path
import csv,hashlib,json,math,re,statistics,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/optimality';checks=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(name,condition):
 assert condition,name
 checks.append(name)
def load(p):
 z=json.loads(p.read_text());check('complete '+str(p.relative_to(root)),z.get('complete',False));return z
s=load(r/'summary.json');a=load(r/'audit.json');build=load(r/'build.json');policy=load(r/'policy.json')
check('new raw counts exact',s['window_count']==a['raw_windows']==288138 and s['median_count']==a['process_medians']==41286)
check('timing analyzer checks',a['checks']==41394)
check('summary and analyzer pinned',a['summary_sha256']==sha(r/'summary.json') and a['analyzer_sha256']==sha(root/'research/kda_system/optimality_analyze.py'))
for p,d in s['input_hashes'].items():check('raw/plan hash '+p,sha(root/p)==d)
for p,d in build['hashes'].items():check('source/binary hash '+p,sha(root/p)==d)
check('original extension untouched',a['original_source_binary_unchanged'])
check('frozen policy hash',a['policy_sha256']==sha(r/'policy.json') and policy['frozen_before_evaluation'])
check('frozen model/fitter',policy['model_sha256']==sha(root/'research/kda_system/optimality_common.py') and policy['fitter_sha256']==sha(root/'research/kda_system/optimality_fit.py'))
check('declared finite space',policy['configuration_space']=={'chunk':[16,32,64,128],'value_rows':[16,32,64,128],'producer_flags':28,'schedule':0} and len(policy['fits'])==80)
for key,z in policy['fits'].items():check('nonnegative fit '+key,len(z['coefficients_ms'])==3 and all(math.isfinite(v) and v>=0 for v in z['coefficients_ms']))
check('all image and stress cells',len(s['rows'])==240 and s['native']['cells']==140 and s['stress']['cells']==100)
lean=s['generic_lean_rows'];check('all stronger-control cells',len(lean)==140 and len(set((z['case'],z['heads'],z['cores']) for z in lean))==140)
gm=lambda z:math.exp(statistics.mean(math.log(v) for v in z))
check('strong-control GM raw derived',math.isclose(s['generic_lean']['GM'],gm(z['speedup'] for z in lean),rel_tol=1e-12))
check('strong-control robust cells retained',sum(z['robust_1_30'] for z in lean)==s['generic_lean']['robust_1_30']==20)
check('strong-control losses retained',sum(z['speedup']<1 for z in lean)==s['generic_lean']['regressions']==11)
for z in lean:
 check('three-process strong cell '+str((z['case'],z['heads'],z['cores'])),len(z['replicates'])==3 and math.isclose(z['speedup'],statistics.median(v['speedup'] for v in z['replicates']),rel_tol=1e-12))
 for v in z['replicates']:check('paired fresh lean ratio '+str((z['case'],z['heads'],z['cores'],v['rep'])),math.isclose(v['speedup'],v['generic_lean_ms']/v['selected_ms'],rel_tol=1e-12))
for name,key,count in [('latency_windows.csv','window_count',288138),('latency_medians.csv','median_count',41286)]:
 with (r/name).open() as f:rows=sum(1 for _ in csv.DictReader(f))
 check('exact CSV rows '+name,rows==s[key]==count)
validation=load(r/'validation.json');serving=load(r/'serving_semantics.json')
check('540 numerical and 39 installed wrapper checks',validation['check_count']==len(validation['checks'])==540 and len(serving['checks'])==39)
check('validator pinned',validation['validator_sha256']==sha(root/'research/kda_system/optimality_validate.py'))
for name,z in [('validation',validation),('installed_wrapper',serving)]:
 check('new extension validation source '+name,z['source_sha256']==sha(root/'research/kda_system/kda_optimality.cpp'))
 def visit(v,path):
  if isinstance(v,dict):
   if 'normalized_rms' in v:check('FP64 error '+path,v['finite'] and math.isfinite(v['normalized_rms']) and v['normalized_rms']<=.02)
   for k,w in v.items():
    if k=='same_chunk_primary_bitwise':check('original supported chunk bitwise '+path,w==(v['chunk']<=64))
    if k in ['pre_mutation_rejection','padded_untouched','untouched','bitwise_equal_prefix','unchanged']:check('state/bitwise '+path+k,w is True)
    visit(w,path+'/'+str(k))
  elif isinstance(v,list):
   for i,w in enumerate(v):visit(w,path+'/'+str(i))
 visit(z,name)
fast=load(r/'dispatch_fast.json');old=load(r/'dispatch_overhead.json')
check('dispatcher exact equivalence',fast['equivalence_checks']==87975 and fast['reference_model_sha256']==policy['model_sha256'] and fast['policy_sha256']==sha(r/'policy.json'))
check('dispatcher sources pinned',fast['source_sha256']==sha(root/'research/kda_system/optimality_dispatch_fast.py') and old['source_sha256']==sha(root/'research/kda_system/optimality_dispatch.py'))
fig=load(r/'figures.json');check('new figure generator pinned',fig['generator_sha256']==sha(root/'research/kda_system/optimality_figures.py') and fig['summary_sha256']==sha(r/'summary.json'))
for p,d in fig['outputs'].items():check('rendered asset hash '+p,sha(root/p)==d)
design=load(root/'reports/kda_system/design_comparison/kernel_design_figure.json')
check('design figure matches implemented AMX',design['amx_source']=='research/kda_system/kda_optimality_impl.inc' and design['amx_source_sha256']==sha(root/design['amx_source']))
check('FSA reference unchanged',design['reference_style']['sha256']==sha(root/'reports/kda_system/design_comparison/iclr2026.pdf'))
macrotext=(root/'paper/generated/optimality_macros.tex').read_text()
for key,v in fig['macro_values'].items():
 value=str(v) if isinstance(v,int) else f'{v:.3f}'
 check('paper macro '+key,'\\newcommand{\\'+key+'}{'+value+'}' in macrotext)
text=subprocess.check_output(['pdftotext',str(root/'paper/main.pdf'),'-'],text=True)
flat=re.sub(r'\s+',' ',text)
for phrase in ['1.159','0.842','1.528','20/140','11 cells regress','0.906','1.072','87,975','288,138','41,286','not global optimality','Generic lean']:
 check('compiled evidence/limits '+phrase,phrase in flat)
for H in [12,24,48,96]:
 for P in [32,48,64,80,96]:
  v=gm(z['speedup'] for z in lean if z['heads']==H and z['cores']==P)
  check('strong grouping compiled '+str((H,P)),f'{v:.3f}' in flat)
presentation=load(root/'reports/kda_system/presentation_audit.json')
check('main paper page boundary',presentation['pdf_sha256']==sha(root/'paper/main.pdf') and presentation['page_map']['Complete serving validation remains open.']<=8)
source=(root/'paper/main.source.tex').read_text()
check('template preserved',r'\usepackage[preprint]{icml2026}' in source and not any(x in source for x in [r'\usepackage{geometry}',r'\setlength{\textheight}',r'\renewcommand{\normalsize}']))
receipt={'complete':True,'checks':checks,'check_count':len(checks),'benchmark_processes':99,'raw_windows':s['window_count'],'process_medians':s['median_count'],'pdf_sha256':sha(root/'paper/main.pdf'),'policy_sha256':sha(r/'policy.json'),'summary_sha256':sha(r/'summary.json'),'source_sha256':sha(Path(__file__)),'scope':'New model/implementation campaign, raw medians/windows, stronger tuned baseline and negative cases, numerical/wrapper contracts, unchanged policy, equivalent dispatch, source/figure/paper consistency. No global optimality/full-model SLO claim.'}
(r/'artifact_audit.json').write_text(json.dumps(receipt,indent=2)+'\n');print('OPTIMALITY ARTIFACT AUDIT PASSED',len(checks),'checks')
