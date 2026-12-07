"""Freeze a separately recorded full-layer follow-up on the winning B4 image case.
No primary worker, frozen plan, candidate, raw result or oracle is modified.
"""
from pathlib import Path
import hashlib,json,datetime
assert Path('/.dockerenv').exists();root=Path('/workspace');base=root/'research/kda_system';out=root/'reports/kda_system/complete_layer/positive';out.mkdir(parents=True,exist_ok=True);sources={}
def write(name,text):
 p=base/name;p.write_text(text);sources[name]=hashlib.sha256(p.read_bytes()).hexdigest()
s=(base/'complete_layer_capture.py').read_text();s=s.replace("['chat_square','large_observation','ragged_batch']","['four_requests']").replace("out/'capture.json'","out/'positive_capture.json'").replace('three deterministic','one follow-up deterministic');write('positive_layer_capture.py',s)
s=(base/'complete_layer_validate.py').read_text();start=s.index('# Nonzero recurrence');footer=s.index("result={'complete':True",start);s=s[:start]+s[footer:];s=s.replace("out/'capture.json'","out/'positive_capture.json'").replace("out/'validation.json'","out/'positive_validation.json'");write('positive_layer_validate.py',s)
s=(base/'complete_layer_worker.py').read_text().replace("complete_layer/validation.json","complete_layer/positive_validation.json");write('positive_layer_worker.py',s)
s=(base/'complete_layer_run.py').read_text().replace("out=root/'reports/kda_system/complete_layer';sha","out=root/'reports/kda_system/complete_layer/positive';out.mkdir(parents=True,exist_ok=True);sha").replace('complete_layer_worker.py','positive_layer_worker.py');write('positive_layer_run.py',s)
(out/'followup_plan.json').write_text(json.dumps({'complete':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'trigger':'Final primary kernel grid: four_requests at32 physical cores has robust >1.30x same-AMX and strongest-CPU cells. Complete-layer transfer on this workload was not in the original three-image plan.','case':'four_requests','cores':[32,48,64,80,96],'repetitions':3,'windows':7,'candidate':'Unchanged C32/SIMD layer policy; no per-shape candidate selection','classification':'Posthoc transfer follow-up, reported separately from predeclared primary full-layer grid','sources':sources},indent=2)+'\n')
