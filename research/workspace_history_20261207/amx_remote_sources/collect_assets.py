from pathlib import Path
import concurrent.futures,urllib.request,json,time,hashlib,datetime
assert Path('/.dockerenv').exists()
r=Path('/workspace/reports/kda_system/assets');r.mkdir(parents=True,exist_ok=True)
rev='f831ab66814297da540d832a5235f8e904f29d06'
jobs=[('kimi_tree','https://huggingface.co/api/models/moonshotai/Kimi-K3/tree/'+rev+'?recursive=true&expand=false'),('weight_index','https://huggingface.co/moonshotai/Kimi-K3/resolve/'+rev+'/model.safetensors.index.json'),('preprocessor','https://huggingface.co/moonshotai/Kimi-K3/resolve/'+rev+'/preprocessor_config.json'),('processor_code','https://huggingface.co/moonshotai/Kimi-K3/resolve/'+rev+'/processing_kimi_k3.py'),('icml_page','https://icml.cc/Conferences/2027/AuthorInstructions'),('icml_style_page','https://icml.cc/Conferences/2026/AuthorInstructions'),('kda_paper','https://arxiv.org/html/2510.26692')]
def fetch(job):
 key,original=job;record={'key':key,'original_url':original,'attempts':[]}
 urls=[original]
 if 'huggingface.co' in original:urls+=[original.replace('huggingface.co','hf-mirror.com')]
 for url in urls:
  for attempt in range(3):
   try:
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'AMX-KDA-Research/1.0'}),timeout=18) as f:data=f.read();final=f.geturl();status=f.status
    dest=r/(key+'.txt');dest.write_bytes(data);record.update(complete=True,file=str(dest.relative_to(Path('/workspace'))),sha256=hashlib.sha256(data).hexdigest(),final_url=final,status=status);return record
   except Exception as e:record['attempts'].append({'url':url,'attempt':attempt+1,'error':str(e)});time.sleep(1+attempt)
 record['complete']=False;return record
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:records=list(pool.map(fetch,jobs))
(r/'retrieval.json').write_text(json.dumps({'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'revision':rev,'records':records},indent=2)+'\n');print(json.dumps(records,indent=2))
