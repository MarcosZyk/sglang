from pathlib import Path
import concurrent.futures,hashlib,json,subprocess,time,urllib.request
assert Path('/.dockerenv').exists()
OUT=Path('/workspace/reports/kda_system/narrative_literature_20261106');DEST=OUT/'sources'
items=[('roofline','https://people.eecs.berkeley.edu/~kubitron/courses/cs252-S09/handouts/papers/RooflineVyNoYellow.pdf'),('goto_gemm','https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf'),('infamax_retry','https://ieeexplore.ieee.org/stampPDF/getPDF.jsp?tp=&arnumber=11520197')]
def fetch(item):
 key,url=item;attempts=[];path=DEST/(key+'.pdf')
 for attempt in range(2):
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as response:raw=response.read();final=response.url
   assert raw.startswith(b'%PDF-'),'Not a PDF'
   path.write_bytes(raw);subprocess.run(['pdftotext','-layout',str(path),str(DEST/(key+'.txt'))],check=True)
   attempts.append(dict(attempt=attempt+1,status='downloaded',final_url=final,bytes=len(raw)));break
  except Exception as e:
   attempts.append(dict(attempt=attempt+1,error=str(e)));time.sleep(1)
 return dict(key=key,url=url,complete=path.exists(),attempts=attempts,sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(fetch,items))
(OUT/'extra_retrieval.json').write_text(json.dumps(results,indent=2)+'\n')
for r in results:print(json.dumps(r),flush=True)
