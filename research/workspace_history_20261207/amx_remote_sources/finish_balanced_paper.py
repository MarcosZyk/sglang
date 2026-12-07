"""Regenerate the reviewable paper only after every benchmark is complete."""
from pathlib import Path
import json,os,subprocess,time
assert Path('/.dockerenv').exists();root=Path('/workspace');r=root/'reports/kda_system';ready=False
for _ in range(30):
 paths=[r/'head_shape/manifest.json',r/'complete_layer/manifest.json',r/'complete_layer/positive/manifest.json',r/'complete_layer/c64_confirm/manifest.json']
 if all(p.exists() and json.loads(p.read_text()).get('complete') for p in paths):ready=True;break
 time.sleep(2)
assert ready,'Benchmark manifest not complete; do not compile a partial result'
env=os.environ.copy();env['LD_PRELOAD']=''
commands=[['python','research/kda_system/scaling_diagnostic_summarize.py'],['python','research/kda_system/balanced_summarize.py'],['python','research/kda_system/revise_balanced_manuscript.py'],['python','research/kda_system/write_balanced_report.py'],['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex'],['python','research/kda_system/balanced_audit.py'],['python','research/kda_system/presentation_audit.py'],['python','research/kda_system/latency_audit.py']]
manifest={'complete':False,'runs':[]}
for i,cmd in enumerate(commands):
 is_tex=cmd[0]=='latexmk';current=env.copy()
 if is_tex:current.update(TEXINPUTS='./style:',BIBINPUTS='./style:')
 log=r/f'balanced_finish_{i}.log'
 with log.open('w') as f:code=subprocess.call(cmd,cwd=root/'paper' if is_tex else root,env=current,stdout=f,stderr=subprocess.STDOUT)
 manifest['runs'].append({'command':cmd,'code':code,'log':str(log.relative_to(root))});(r/'balanced_finish.json').write_text(json.dumps(manifest,indent=2)+'\n');assert code==0,log
manifest['complete']=True;(r/'balanced_finish.json').write_text(json.dumps(manifest,indent=2)+'\n');print('BALANCED PAPER AND EXPERIMENT AUDIT COMPLETE',flush=True)
