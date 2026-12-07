from pathlib import Path
import concurrent.futures,hashlib,json,subprocess,time,urllib.request
assert Path('/.dockerenv').exists()
OUT=Path('/workspace/reports/kda_system/narrative_literature_20261106');DEST=OUT/'sources'
items=[('flashattention4','https://arxiv.org/pdf/2603.05451','FlashAttention-4'),('flashinfer','https://arxiv.org/pdf/2501.01005','FlashInfer'),('nomad','https://proceedings.neurips.cc/paper_files/paper/2024/file/ccda3c632cc8590ee60ca5ba226a4c30-Paper-Conference.pdf','NoMAD')]
def fetch(item):
 key,url,title=item;attempts=[];path=DEST/(key+'.pdf')
 for attempt in range(3):
  try:
   req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
   with urllib.request.urlopen(req,timeout=20) as response:raw=response.read();final=response.url
   assert raw.startswith(b'%PDF-'),'Not a PDF';path.write_bytes(raw)
   txt=DEST/(key+'.txt');subprocess.run(['pdftotext','-layout',str(path),str(txt)],check=True)
   assert title.lower() in txt.read_text()[:8000].lower(),'Title mismatch'
   attempts.append(dict(attempt=attempt+1,status='downloaded and title checked',final_url=final,bytes=len(raw)));break
  except Exception as e:attempts.append(dict(attempt=attempt+1,error=str(e)));time.sleep(1)
 return dict(key=key,url=url,complete=path.exists() and 'checked' in attempts[-1].get('status',''),attempts=attempts,sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(fetch,items))
(OUT/'latest_retrieval.json').write_text(json.dumps(results,indent=2)+'\n')
for r in results:print(json.dumps(r),flush=True)
