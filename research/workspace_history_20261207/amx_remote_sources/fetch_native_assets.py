from pathlib import Path
import urllib.request,json,time,hashlib,concurrent.futures,zipfile,io,datetime
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system/assets');rev='f831ab66814297da540d832a5235f8e904f29d06'
files=['kimi_k3_processor.py','kimi_k3_vision_processing.py','media_utils.py','modeling_kimi_k3.py','modeling_kimi_linear.py','configuration_kimi_k3.py','tokenization_kimi.py','tokenizer_config.json','tiktoken.model','encoding_k3.py','LICENSE']
jobs=[(f,'https://hf-mirror.com/moonshotai/Kimi-K3/resolve/'+rev+'/'+f) for f in files]+[('icml2026.zip','https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip')]
def fetch(job):
 name,url=job;rec={'name':name,'url':url,'attempts':[]}
 for i in range(3):
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'AMX-KDA-research/1.0'}),timeout=18) as f:data=f.read()
   (r/name).write_bytes(data);rec.update(complete=True,sha256=hashlib.sha256(data).hexdigest());return rec
  except Exception as e:rec['attempts'].append(str(e));time.sleep(i+1)
 rec['complete']=False;return rec
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(fetch,jobs))
p=r/'icml2026.zip'
if p.exists():
 with zipfile.ZipFile(p) as z:
  dest=Path('/workspace/paper/style');dest.mkdir(exist_ok=True)
  for n in z.namelist():
   if n.endswith(('.sty','.bst','.tex','.bib')):(dest/Path(n).name).write_bytes(z.read(n))
(r/'native_assets.json').write_text(json.dumps({'revision':rev,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'records':records,'style_note':'ICML2026 official style retained for working draft; no retrieved 2027 style download identified.'},indent=2)+'\n');print(json.dumps(records,indent=2))
