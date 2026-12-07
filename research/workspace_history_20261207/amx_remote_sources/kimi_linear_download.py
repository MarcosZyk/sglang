"""Download the pinned 48B Kimi Linear model inside Docker; verify upstream hashes."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,os,time,urllib.request
assert Path('/.dockerenv').exists()
root=Path('/workspace');report=root/'reports/kimi_linear_e2e';report.mkdir(exist_ok=True)
a=argparse.ArgumentParser();a.add_argument('--metadata-only',action='store_true');a.add_argument('--workers',type=int,default=4);args=a.parse_args()
metadata=json.loads((report/'metadata_hf-mirror.com.json').read_text());repo=metadata['id'];revision=metadata['sha'];endpoint='https://hf-mirror.com'
output=root/'models/Kimi-Linear-48B-A3B-Instruct';output.mkdir(exist_ok=True)
small=['README.md','chat_template.jinja','config.json','configuration_kimi.py','generation_config.json','model.safetensors.index.json','modeling_kimi.py','special_tokens_map.json','tiktoken.model','tokenization_kimi.py','tokenizer_config.json']
entries={z['rfilename']:z for z in metadata['siblings']}
def digest(path,algorithm):
 h=hashlib.new(algorithm)
 if algorithm=='sha1':h.update(f'blob {path.stat().st_size}\0'.encode())
 with path.open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()
def verify(p,z):
 if not p.exists() or p.stat().st_size!=z['size']:return False
 lfs=z.get('lfs') or {}
 return digest(p,'sha256')==lfs['sha256'] if 'sha256' in lfs else digest(p,'sha1')==z['blobId']
def download(name):
 z=entries[name];p=output/name;partial=p.with_suffix(p.suffix+'.partial');errors=[]
 if not verify(p,z):
  for attempt in range(8):
   try:
    offset=partial.stat().st_size if partial.exists() else 0
    if offset==z['size']:
     if verify(partial,z):partial.replace(p);break
     raise RuntimeError('Complete partial failed checksum; preserve for inspection')
    headers={'User-Agent':'amx-research'}
    if offset:headers['Range']=f'bytes={offset}-'
    url=f'{endpoint}/{repo}/resolve/{revision}/{name}?download=true'
    if offset:url+=f'&resume={offset}'
    req=urllib.request.Request(url,headers=headers)
    with urllib.request.urlopen(req,timeout=45) as resp:
     if offset and resp.status!=206:raise RuntimeError('Resume response is not 206')
     if offset and not resp.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise RuntimeError('Unexpected Content-Range')
     last=time.monotonic();start=last;initial=offset
     with partial.open('ab' if offset else 'wb') as f:
      while b:=resp.read(8*1024**2):
       f.write(b);offset+=len(b)
       if time.monotonic()-last>20:
        print(f'{name}: {offset/1e9:.2f}/{z["size"]/1e9:.2f} GB, {(offset-initial)/(time.monotonic()-start)/1e6:.1f} MB/s',flush=True);last=time.monotonic()
    if not verify(partial,z):raise RuntimeError('Size/upstream checksum mismatch')
    partial.replace(p);break
   except Exception as e:
    errors.append(str(e));print('RETRY',name,attempt+1,str(e),flush=True)
    if attempt==7:raise
    time.sleep(min(attempt+1,5))
 print('VERIFIED',name,p.stat().st_size,flush=True)
 return name,dict(size=p.stat().st_size,sha256=digest(p,'sha256'),upstream_lfs=z.get('lfs'),upstream_blob_id=z.get('blobId'),errors=errors)
records={}
for name in small:records[name]=download(name)[1]
(report/'model_metadata_receipt.json').write_text(json.dumps(dict(complete=True,repo=repo,revision=revision,endpoint=endpoint,files=records),indent=2)+'\n')
config=json.loads((output/'config.json').read_text());print('PINNED CONFIG',json.dumps(config,indent=2),flush=True)
if not args.metadata_only:
 shards=sorted({name for name in entries if name.endswith('.safetensors')})
 needed=sum(entries[n]['size'] for n in shards if not (output/n).exists());available=os.statvfs(output).f_bavail*os.statvfs(output).f_frsize
 if available<needed+20*1024**3:raise RuntimeError('Insufficient remaining disk margin for weights')
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
  for n,z in ex.map(download,shards):records[n]=z
 receipt=dict(complete=True,repo=repo,revision=revision,endpoint=endpoint,files=records,weight_bytes=sum(records[n]['size'] for n in shards),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (output/'source.json').write_text(json.dumps(receipt,indent=2)+'\n');(report/'model_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print('COMPLETE CHECKPOINT VERIFIED',receipt['weight_bytes'],flush=True)
