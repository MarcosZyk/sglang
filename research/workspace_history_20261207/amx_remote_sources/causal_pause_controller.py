from pathlib import Path
import sys,time,json,os
assert Path('/.dockerenv').exists()
O=Path('/workspace/reports/kda_system/causal_diagnosis_20261109/background_pause_control');seq=int(sys.argv[1]);plan=json.loads((O/'plan.json').read_text());stage=plan['stages'][seq]
tmp=O/'control.tmp';tmp.write_text(json.dumps(dict(seq=seq,stage=stage))+'\n');os.replace(tmp,O/'control.json');deadline=time.monotonic()+180
while True:
 try:s=json.loads((O/'status.json').read_text())
 except (FileNotFoundError,json.JSONDecodeError):s={}
 if s.get('error'):raise RuntimeError(s['error'])
 if seq in s.get('finished',[]):break
 assert time.monotonic()<deadline,'phase deadline';time.sleep(.1)
print('CONTROL PHASE DONE',seq,stage,flush=True)
