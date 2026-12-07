"""Resumable bounded HTTP range download with upstream full-file LFS verification.

Preserve the earlier contiguous partial prefix; completed disjoint ranges are
recorded only after fsync. An interrupted range is overwritten on retry. No
checkpoint shard gets its final filename before its upstream SHA256 matches.
"""
from pathlib import Path
import argparse, concurrent.futures as cf, hashlib, json, os, threading, time, urllib.request
assert Path('/.dockerenv').exists()
root=Path('/workspace'); report=root/'reports/kimi_linear_e2e'
metadata=json.loads((report/'metadata_hf-mirror.com.json').read_text())
repo=metadata['id']; revision=metadata['sha']; endpoint='https://hf-mirror.com'
output=root/'models/Kimi-Linear-48B-A3B-Instruct'
a=argparse.ArgumentParser(); a.add_argument('--workers',type=int,default=48)
a.add_argument('--block-mib',type=int,default=128); args=a.parse_args()
entries={z['rfilename']:z for z in metadata['siblings']}
lock=threading.Lock(); states={}; descriptors={}; jobs=[]

def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  while b:=f.read(8*1024**2):h.update(b)
 return h.hexdigest()

def valid(p,z):
 return p.exists() and p.stat().st_size==z['size'] and digest(p)==z['lfs']['sha256']

def write_state(name):
 p=output/(name+'.ranges.json'); temp=p.with_suffix('.tmp')
 temp.write_text(json.dumps(states[name],sort_keys=True)+'\n'); temp.replace(p)

names=sorted(n for n in entries if n.endswith('.safetensors'))
for name in names:
 z=entries[name]; final=output/name
 if valid(final,z):print('ALREADY VERIFIED',name,flush=True);continue
 partial=output/(name+'.partial'); statepath=output/(name+'.ranges.json')
 if statepath.exists():
  state=json.loads(statepath.read_text())
  assert state['revision']==revision and state['size']==z['size']
 else:
  prefix=partial.stat().st_size if partial.exists() else 0
  if prefix==z['size']:
   if valid(partial,z):partial.replace(final);continue
   raise RuntimeError('Complete old partial does not match upstream; preserved')
  state=dict(revision=revision,size=z['size'],prefix=prefix,block=args.block_mib*1024**2,done=[])
 states[name]=state;descriptors[name]=os.open(partial,os.O_RDWR|os.O_CREAT,0o644)
 write_state(name)
 for start in range(state['prefix'],z['size'],state['block']):
  end=min(start+state['block'],z['size'])
  if start not in state['done']:jobs.append((name,start,end))
# Mix shards so one poor route does not serialize the whole checkpoint.
jobs.sort(key=lambda j:(j[1]-states[j[0]]['prefix'],j[0]))
remaining=sum(end-start for _,start,end in jobs)
free=os.statvfs(output).f_bavail*os.statvfs(output).f_frsize
if free<remaining+20*1024**3:raise RuntimeError('Insufficient disk margin')
print('RANGE DOWNLOAD',len(jobs),'blocks',round(remaining/1e9,2),'GB',args.workers,'workers',flush=True)
started=time.monotonic();completed=0

def fetch(job):
 name,start,end=job
 position=start
 for attempt in range(10):
  try:
   attempt_start=position
   req=urllib.request.Request(f'{endpoint}/{repo}/resolve/{revision}/{name}?download=true&range={position}-{end-1}&attempt={attempt}',headers={'User-Agent':'amx-research','Range':f'bytes={position}-{end-1}'})
   with urllib.request.urlopen(req,timeout=45) as response:
    expected=f'bytes {position}-{end-1}/{entries[name]["size"]}'
    if response.status!=206 or response.headers.get('Content-Range')!=expected:
     raise RuntimeError(f'Invalid HTTP range response: {response.status} {response.headers.get("Content-Range")}')
    begin=time.monotonic()
    while position<end:
     block=response.read(min(2*1024**2,end-position))
     if not block:raise RuntimeError('Truncated range')
     written=0
     while written<len(block):written+=os.pwrite(descriptors[name],block[written:],position+written)
     position+=len(block)
     elapsed=time.monotonic()-begin
     if position<end and elapsed>60 and (position-attempt_start)/elapsed<300000:
      raise TimeoutError('Sustained slow route; retry this bounded range')
   os.fsync(descriptors[name])
   with lock:
    states[name]['done'].append(start);write_state(name)
   return end-start
  except Exception as exc:
   print('RETRY RANGE',name,start,attempt+1,type(exc).__name__,str(exc)[:200],flush=True)
   if attempt==9:raise
   time.sleep(min(attempt+1,5))

try:
 with cf.ThreadPoolExecutor(max_workers=args.workers) as executor:
  for future in cf.as_completed([executor.submit(fetch,j) for j in jobs]):
   completed+=future.result()
   if completed//(1024**3)!=(completed-future.result())//(1024**3):
    print('RANGE PROGRESS',round(completed/1e9,2),'/',round(remaining/1e9,2),'GB',round(completed/(time.monotonic()-started)/1e6,1),'MB/s',flush=True)
finally:
 for fd in descriptors.values():os.close(fd)
records=json.loads((report/'model_metadata_receipt.json').read_text())['files']
for name in names:
 z=entries[name];p=output/name;partial=output/(name+'.partial')
 if not p.exists():
  if not valid(partial,z):raise RuntimeError(f'Upstream SHA256 mismatch: {name}; partial preserved')
  partial.replace(p)
 records[name]=dict(size=p.stat().st_size,sha256=digest(p),upstream_lfs=z['lfs'],upstream_blob_id=z['blobId'])
 print('VERIFIED',name,p.stat().st_size,flush=True)
receipt=dict(complete=True,repo=repo,revision=revision,endpoint=endpoint,files=records,
 weight_bytes=sum(records[n]['size'] for n in names),
 downloader='bounded HTTP206 disjoint ranges; fsync receipt; upstream full-file SHA256',
 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(output/'source.json').write_text(json.dumps(receipt,indent=2)+'\n')
(report/'model_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('COMPLETE CHECKPOINT VERIFIED',receipt['weight_bytes'],flush=True)
