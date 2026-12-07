from pathlib import Path
import urllib.request,json,time,struct,hashlib,concurrent.futures,datetime,re
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system/assets');rev='f831ab66814297da540d832a5235f8e904f29d06'
def read_range(shard,lo,hi):
 url='https://hf-mirror.com/moonshotai/Kimi-K3/resolve/'+rev+'/'+shard
 attempts=[]
 for i in range(3):
  try:
   req=urllib.request.Request(url,headers={'User-Agent':'AMX-KDA-Research/1.0','Range':f'bytes={lo}-{hi}'})
   with urllib.request.urlopen(req,timeout=30) as f:
    cr=f.headers.get('Content-Range','');status=f.status
    if status!=206 or not cr.startswith(f'bytes {lo}-{hi}/'):raise RuntimeError(f'Range not honored: status={status} content_range={cr}')
    raw=f.read(hi-lo+2)
   if len(raw)!=hi-lo+1:raise RuntimeError(f'length={len(raw)} expected={hi-lo+1}')
   return raw,{'url':url,'lo':lo,'hi':hi,'sha256':hashlib.sha256(raw).hexdigest(),'range':cr,'attempts':attempts}
  except Exception as e:attempts.append(str(e));time.sleep(i+1)
 raise RuntimeError(json.dumps(attempts))
def inspect(shard):
 result={'shard':shard}
 try:
  raw,meta=read_range(shard,0,7);n=struct.unpack('<Q',raw)[0];assert n<32*1024**2,n
  header,meta2=read_range(shard,8,7+n);dest=r/(shard+'.header.json');dest.write_bytes(header);obj=json.loads(header)
  selected={k:v for k,v in obj.items() if k.startswith(('vision_tower.','mm_projector.','language_model.model.layers.0.self_attn.','language_model.model.layers.0.input_layernorm.','language_model.model.layers.0.self_attention_res'))}
  result.update(complete=True,header_length=n,selected=selected,selected_bytes=sum(v['data_offsets'][1]-v['data_offsets'][0] for v in selected.values()),requests=[meta,meta2])
 except Exception as e:result.update(complete=False,error=str(e))
 return result
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(inspect,['model-00001-of-000096.safetensors','model-00095-of-000096.safetensors','model-00096-of-000096.safetensors']))
(r/'range_inspection.json').write_text(json.dumps({'complete':all(x['complete'] for x in results),'revision':rev,'shards':results,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()},indent=2)+'\n');print(json.dumps([{k:v for k,v in x.items() if k!='selected'} for x in results],indent=2))
