"""Render/compile the mechanism-model manuscript in Docker and report page/layout checks."""
from pathlib import Path
import json,os,re,subprocess
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/mechanism_model';env=os.environ.copy();env['LD_PRELOAD']=''
for args,cwd,log in [(['python','research/kda_system/revise_balanced_manuscript.py'],root,'render.log'),(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex'],root/'paper','latex.log')]:
    current=env.copy()
    if args[0]=='latexmk':current.update(TEXINPUTS='./style:',BIBINPUTS='./style:')
    print('RUN',' '.join(args),flush=True)
    proc=subprocess.run(args,cwd=cwd,env=current,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (r/log).write_text(proc.stdout)
    if proc.returncode:print(proc.stdout[-10000:],flush=True);raise RuntimeError(args)
text=subprocess.check_output(['pdftotext','-layout',str(root/'paper/main.pdf'),'-'],text=True)
pages=[p for p in text.split('\f') if p.strip()]
(r/'manuscript_text.txt').write_text(text)
terms=['References','Background and Motivation','Architectural Design of KDA','GPU model:','AMX model:','Layout-native operand','Dependency-aware state','Model-guided chunk','Evaluation','Related Work','Conclusion','Assumptions, Derivation']
result={'complete':True,'pages':len(pages),'page_map':{term:[i+1 for i,p in enumerate(pages) if term in p] for term in terms},'overfull_lines':[s for s in (root/'paper/main.log').read_text().splitlines() if 'Overfull' in s],'undefined':bool(re.search(r'Citation .* undefined|There were undefined references|Undefined control sequence',(root/'paper/main.log').read_text()))}
(r/'manuscript_layout.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)
