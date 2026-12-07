"""Retrieve selected pinned K3 tensors; never request the full TB checkpoint."""
from pathlib import Path
import urllib.request,json,time,struct,hashlib,datetime,concurrent.futures,subprocess
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system/assets');meta=json.loads((r/'range_inspection.json').read_text());revision=meta['revision'];dest=Path('/workspace/.cache/kda_trained');dest.mkdir(exist_ok=True);records=[];previous=json.loads((r/'selected_weights.json').read_text())['records'] if (r/'selected_weights.json').exists() else []
def file_sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 return h.hexdigest()
expected={x['shard']:x.get('sha256') for x in previous}
def retrieve(shard,lo,hi):
 url=f'https://hf-mirror.com/moonshotai/Kimi-K3/resolve/{revision}/{shard}';errors=[]
 for attempt in range(4):
  try:
   req=urllib.request.Request(url,headers={'User-Agent':'AMX-KDA-Research/1.0','Range':f'bytes={lo}-{hi}'})
   with urllib.request.urlopen(req,timeout=90) as f:
    cr=f.headers.get('Content-Range','')
    if f.status!=206 or not cr.startswith(f'bytes {lo}-{hi}/'):raise ValueError(f'Unhonored Range {f.status} {cr}')
    raw=f.read(hi-lo+2)
   if len(raw)!=hi-lo+1:raise ValueError('truncated range')
   return raw,{'lo':lo,'hi':hi,'sha256':hashlib.sha256(raw).hexdigest(),'errors':errors}
  except Exception as e:errors.append(str(e));time.sleep(1+attempt)
 raise RuntimeError(errors)
for s in meta['shards']:
 selected=sorted(s['selected'].items(),key=lambda x:x[1]['data_offsets'][0]);header={};n=0
 for name,v in selected:
  count=v['data_offsets'][1]-v['data_offsets'][0];header[name]={'dtype':v['dtype'],'shape':v['shape'],'data_offsets':[n,n+count]};n+=count
 rawheader=json.dumps(header,separators=(',',':')).encode();rawheader+=b' '*((-len(rawheader))%8);offset=8+len(rawheader);path=dest/(s['shard'].split('.')[0]+'.selected.safetensors');requests=[]
 if path.exists() and path.stat().st_size==offset+n:
  assert expected.get(s['shard']) is None or file_sha(path)==expected[s['shard']], 'Cached trained tensor hash mismatch'
  cached=next((x for x in previous if x['shard']==s['shard']),{'shard':s['shard'],'path':str(path.relative_to('/workspace')),'bytes':path.stat().st_size});cached['cached']=True;records.append(cached);continue
 jobs=[];groups=[]
 for name,v in selected:
  lo,hi=v['data_offsets'];outlo=header[name]['data_offsets'][0]
  if groups and groups[-1][1]==lo:groups[-1][1]=hi
  else:groups.append([lo,hi,outlo])
 for lo,hi,outlo in groups:
  for start in range(lo,hi,16*1024**2):
   end=min(hi,start+16*1024**2);jobs.append((s['shard'],8+s['header_length']+start,8+s['header_length']+end-1,offset+outlo+start-lo))
 tmp=path.with_suffix('.partial')
 with tmp.open('wb') as f:
  f.write(struct.pack('<Q',len(rawheader)));f.write(rawheader);f.truncate(offset+n)
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
   def job(x):raw,info=retrieve(*x[:3]);return x[3],raw,info
   for i,(loc,raw,info) in enumerate(pool.map(job,jobs)):
    f.seek(loc);f.write(raw);requests.append(info)
    if i%10==0:print(s['shard'],i,'/',len(jobs),flush=True)
 tmp.rename(path)
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 assert expected.get(s['shard']) is None or h.hexdigest()==expected[s['shard']], 'Pinned trained tensor hash mismatch'
 records.append({'shard':s['shard'],'path':str(path.relative_to('/workspace')),'bytes':path.stat().st_size,'sha256':h.hexdigest(),'tensors':list(header),'requests':requests})
 (r/'selected_weights.json').write_text(json.dumps({'complete':False,'revision':revision,'records':records},indent=2)+'\n')
(r/'selected_weights.json').write_text(json.dumps({'complete':True,'revision':revision,'records':records,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n')
# Reuse the packaged upstream LICENSE/NOTICE when their receipt matches.
lic=json.loads((r/'cpu_license_retrieval.json').read_text())
license_root=Path('/workspace/research/kda_system')
if not all((license_root/(rec['name']+'.kimi-k3-in-c')).exists() and file_sha(license_root/(rec['name']+'.kimi-k3-in-c'))==rec['sha256'] for rec in lic['records']):
 subprocess.run(['python',str(license_root/'fetch_cpu_license.py')],check=True)
print('Selected weights complete',flush=True)
