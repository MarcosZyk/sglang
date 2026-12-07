"""Retrieve user-requested full texts inside Docker with bounded retries."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,subprocess,time,urllib.request
assert Path('/.dockerenv').exists()
root=Path('/workspace');dest=root/'reports/kda_system/design_comparison';dest.mkdir(exist_ok=True)
papers=[('iclr2026','https://proceedings.iclr.cc/paper_files/paper/2026/file/428ceef2cd8a53add7213e04d1746479-Paper-Conference.pdf'),('arxiv2502_11089','https://arxiv.org/pdf/2502.11089')]
def fetch(item):
 key,url=item;p=dest/(key+'.pdf');attempts=[]
 if p.exists() and p.read_bytes()[:5]==b'%PDF-':
  attempts.append({'status':'existing validated PDF'})
 else:
  for attempt in range(3):
   try:
    req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (research literature review)'})
    with urllib.request.urlopen(req,timeout=35) as response:data=response.read();status=response.status;final=response.url
    assert data.startswith(b'%PDF-'), 'Not a PDF response'
    p.write_bytes(data);attempts.append({'attempt':attempt+1,'status':status,'final_url':final,'bytes':len(data)});break
   except Exception as e:
    attempts.append({'attempt':attempt+1,'error':str(e)})
    if attempt<2:time.sleep(1+attempt)
 if not p.exists():return {'key':key,'url':url,'complete':False,'attempts':attempts}
 text=dest/(key+'.txt');subprocess.run(['pdftotext','-layout',str(p),str(text)],check=True)
 return {'key':key,'url':url,'complete':True,'attempts':attempts,'pdf':str(p.relative_to(root)),'text':str(text.relative_to(root)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'text_sha256':hashlib.sha256(text.read_bytes()).hexdigest(),'pages':subprocess.check_output(['pdfinfo',str(p)],text=True),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 results=list(pool.map(fetch,papers))
(dest/'retrieval.json').write_text(json.dumps({'complete':all(x['complete'] for x in results),'records':results},indent=2)+'\n')
for x in results:
 print(json.dumps(x,indent=2))
 if x['complete']:print((root/x['text']).read_text()[:6500])
