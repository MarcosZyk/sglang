from pathlib import Path
import concurrent.futures,hashlib,json,subprocess,time,urllib.request
assert Path('/.dockerenv').exists()
OUT=Path('/workspace/reports/kda_system/narrative_literature_20261106');DEST=OUT/'sources'
items=[('fastweights_correct','https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf','Linear Transformers Are Secretly Fast Weight Programmers'),('roofline_retry','https://crd.lbl.gov/assets/pubs_presos/roofline.pdf','Roofline')]
def fetch(item):
 key,url,title=item;attempts=[];path=DEST/(key+'.pdf')
 for attempt in range(3):
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as response:raw=response.read();final=response.url
   assert raw.startswith(b'%PDF-'),'Not a PDF';path.write_bytes(raw)
   txt=DEST/(key+'.txt');subprocess.run(['pdftotext','-layout',str(path),str(txt)],check=True)
   assert title.lower() in txt.read_text()[:7000].lower(),'Title mismatch'
   attempts.append(dict(attempt=attempt+1,status='downloaded and title checked',final_url=final,bytes=len(raw)));break
  except Exception as e:attempts.append(dict(attempt=attempt+1,error=str(e)));time.sleep(1)
 return dict(key=key,url=url,complete=path.exists() and 'checked' in attempts[-1].get('status',''),attempts=attempts,sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(fetch,items))
(OUT/'corrected_retrieval.json').write_text(json.dumps(dict(records=results,excluded_wrong_identifier=dict(key='fastweights',arxiv='2102.11101',reason='Retrieved nuclear-physics paper; excluded from review and bibliography')),indent=2)+'\n')
for r in results:print(json.dumps(r),flush=True)
