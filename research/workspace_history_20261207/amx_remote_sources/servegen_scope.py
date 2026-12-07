"""Declared structural subset; no timing-dependent case selection."""
from pathlib import Path
import hashlib,json
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation'
SCOPE_PATH=OUT/'compact_scope.json'
SCOPE=json.loads(SCOPE_PATH.read_text());SCOPE_SHA256=hashlib.sha256(SCOPE_PATH.read_bytes()).hexdigest()
PLAN=json.loads((OUT/'plan.json').read_text());PLAN_SHA256=hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest()
assert SCOPE['complete'] and SCOPE['original_plan_sha256']==PLAN_SHA256
assert SCOPE['cores']==[32,48,64,80,96] and SCOPE['reps']==[0,1,2]
_plan_cases={r['case_id']:r for r in PLAN['cases']}
def case_ids(stage):
 ids=SCOPE[stage+'_cases']
 assert ids and len(ids)==len(set(ids))
 if stage!='layer':assert set(ids)<=set(_plan_cases)
 return ids
for _stage in ['kernel','grid','layer']:case_ids(_stage)
def coverage(j,stage,cores,rep):
 if not j.get('complete') or j.get('cores')!=cores or j.get('rep')!=rep:return False
 key='name' if stage=='layer' else 'case_id'
 rows=j.get('rows',[]);names=[r[key] for r in rows]
 if len(names)!=len(set(names)) or not set(case_ids(stage))<=set(names):return False
 if stage=='layer':
  capture=OUT/'native_capture.json'
  if not capture.exists() or j.get('capture_sha256')!=hashlib.sha256(capture.read_bytes()).hexdigest():return False
  required={'baseline','optimized'}
 elif stage=='grid':
  if j.get('plan_sha256')!=PLAN_SHA256:return False
  required={f'lean_C{c}_V{v}' for c in [16,32,64,128] for v in [16,32,64,128]}|{'out_model','out_paired64'}
 else:
  if j.get('plan_sha256')!=PLAN_SHA256:return False
  required={'core_baseline','core_optimized','out_lean64','out_paired64','out_model','out_matched_lean'}
 for r in rows:
  if r[key] not in case_ids(stage):continue
  if not required<=set(r['variants']):return False
  for v in required:
   z=r['variants'][v]
   if z.get('median_ms',0)<=0 or len(z.get('windows_ms',[]))!=(3 if stage=='layer' else PLAN['windows']):return False
  if stage!='layer':
   original=_plan_cases[r[key]]
   if r['lengths']!=original['lengths'] or r['heads']!=original['heads']:return False
 return True
def receipt_complete(path,stage,cores,rep):
 if not path.exists():return False
 try:return coverage(json.loads(path.read_text()),stage,cores,rep)
 except (KeyError,ValueError,TypeError):return False
