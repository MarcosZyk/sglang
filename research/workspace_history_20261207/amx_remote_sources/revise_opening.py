"""Install the academic opening; preserve the previous packaged opening.
Docker-only writing/build work. No kernel, policy, data or baseline change.
"""
from pathlib import Path
import hashlib,json,re,tarfile
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/writing_revision';r.mkdir(parents=True,exist_ok=True)
archive=root/'reports/kda_system/amx_kda_icml_artifact.tar.gz'
if not (r/'previous_main.source.tex').exists():
 with tarfile.open(archive,'r:gz') as tar:
  for name in ['paper/main.source.tex','paper/abstract.source.tex']:
   (r/('previous_'+Path(name).name)).write_bytes(tar.extractfile(name).read())
p=root/'paper/main.source.tex';t=p.read_text()
if r'\section{Introduction}' in t:
 start=t.index(r'\section{Introduction}');end=t.index(r'\section{Operator and Workload}',start)
 t=t[:start]+r'\input{introduction.source}'+'\n\n'+t[end:];p.write_text(t)
else:
 assert r'\input{introduction.source}' in t
abstract=(root/'paper/abstract.source.tex').read_text();intro=(root/'paper/introduction.source.tex').read_text()
print('OPENING INSTALLED',len(abstract.split()),'abstract words;',len(intro.split()),'introduction words')
print('No paragraph labels in introduction:',r'\paragraph{' not in intro)
