from pathlib import Path
import urllib.request,json,time,base64,hashlib,concurrent.futures
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system/assets');rev='81bb6c23ccee2154bc35cad922588ab66494a9a9';old=r/'cpu_license_retrieval.json'
if old.exists() and not (r/'cpu_license_initial_errors.json').exists():(r/'cpu_license_initial_errors.json').write_bytes(old.read_bytes())
def retrieve(name):
 url=f'https://api.github.com/repos/FareedKhan-dev/kimi-k3-in-c/contents/{name}?ref={rev}';errors=[]
 for attempt in range(4):
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'AMX-KDA-Research/1.0','Accept':'application/vnd.github+json'}),timeout=25) as f:response=json.loads(f.read())
   raw=base64.b64decode(response['content']);text=raw.decode();assert text.strip()
   if name=='LICENSE':assert 'Apache License' in text and 'Version 2.0' in text
   Path('/workspace/research/kda_system/'+name+'.kimi-k3-in-c').write_text(text)
   return {'name':name,'url':url,'complete':True,'sha256':hashlib.sha256(raw).hexdigest(),'git_blob':response['sha'],'errors':errors}
  except Exception as e:errors.append(repr(e));time.sleep(attempt+1)
 return {'name':name,'url':url,'complete':False,'errors':errors}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:records=list(pool.map(retrieve,['LICENSE','NOTICE']))
(r/'cpu_license_retrieval.json').write_text(json.dumps({'complete':all(x['complete'] for x in records),'license':'Apache-2.0','records':records},indent=2)+'\n');assert all(x['complete'] for x in records),records
print('Retrieved Apache-2.0 LICENSE and NOTICE')
