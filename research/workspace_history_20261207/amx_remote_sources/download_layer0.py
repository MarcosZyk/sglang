"""Validated pinned HTTP range download of missing trained dense layer-0 weights."""
from pathlib import Path
import concurrent.futures, datetime, hashlib, json, struct, time, urllib.request
assert Path('/.dockerenv').exists()
root = Path('/workspace'); r = root/'reports/kda_system'; out = r/'complete_layer'; out.mkdir(exist_ok=True)
meta = json.loads((r/'assets/range_inspection.json').read_text()); revision = meta['revision']
shard = 'model-00001-of-000096.safetensors'
head = json.loads((r/'assets'/f'{shard}.header.json').read_text())
selected = {k:v for k,v in head.items() if k.startswith('language_model.model.layers.0.') and any(p in k for p in ['.mlp.', '.mlp_res_', '.post_attention_layernorm.'])}
assert len(selected) == 6, list(selected)
header_length = next(s['header_length'] for s in meta['shards'] if s['shard']==shard)
path = root/'.cache/kda_trained/layer0_dense_extra.safetensors'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2), b''):h.update(b)
 return h.hexdigest()
receipt = out/'weights.json'
if receipt.exists() and path.exists():
 old=json.loads(receipt.read_text()); assert old['complete'] and old['sha256']==sha(path)
 print('Validated cached complete-layer tensors'); raise SystemExit
entries=sorted(selected.items(), key=lambda x:x[1]['data_offsets'][0]); header={}; count=0; jobs=[]
for name,v in entries:
 lo,hi=v['data_offsets']; header[name]={'dtype':v['dtype'],'shape':v['shape'],'data_offsets':[count,count+hi-lo]}
 for start in range(lo,hi,16*1024**2):
  end=min(hi,start+16*1024**2); jobs.append((8+header_length+start,8+header_length+end-1,count+start-lo))
 count+=hi-lo
raw=json.dumps(header,separators=(',',':')).encode(); raw+=b' '*((-len(raw))%8); offset=8+len(raw)
url=f'https://hf-mirror.com/moonshotai/Kimi-K3/resolve/{revision}/{shard}'
def retrieve(job):
 lo,hi,loc=job; errors=[]
 for attempt in range(4):
  try:
   req=urllib.request.Request(url,headers={'Range':f'bytes={lo}-{hi}','User-Agent':'AMX-KDA-Research/1.0'})
   with urllib.request.urlopen(req,timeout=90) as f:
    cr=f.headers.get('Content-Range',''); assert f.status==206 and cr.startswith(f'bytes {lo}-{hi}/'),(f.status,cr)
    data=f.read(hi-lo+2)
   assert len(data)==hi-lo+1
   return loc,data,{'lo':lo,'hi':hi,'content_range':cr,'sha256':hashlib.sha256(data).hexdigest(),'errors':errors}
  except Exception as e:
   errors.append(repr(e)); time.sleep(1+attempt)
 raise RuntimeError((job,errors))
requests=[]; partial=path.with_suffix('.partial')
with partial.open('wb') as f:
 f.write(struct.pack('<Q',len(raw))); f.write(raw); f.truncate(offset+count)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for i,(loc,data,info) in enumerate(pool.map(retrieve,jobs)):
   f.seek(offset+loc); f.write(data); requests.append(info)
   if i%8==0:print('LAYER0 RANGE',i+1,'/',len(jobs),flush=True)
partial.replace(path)
result={'complete':True,'revision':revision,'url':url,'shard':shard,'path':str(path.relative_to(root)), 'bytes':path.stat().st_size,'sha256':sha(path),'selected':selected,'requests':requests,'source_sha256':sha(Path(__file__)),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
receipt.write_text(json.dumps(result,indent=2)+'\n'); print('COMPLETE LAYER WEIGHTS',result['bytes'],result['sha256'],flush=True)
