"""Fetch primary literature inside Docker, with resumable copies and retry receipts."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,subprocess,time,urllib.request
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/kda_system/narrative_literature_20261106';DEST=OUT/'sources';DEST.mkdir(exist_ok=True)
papers=[('attention','1706.03762'),('vllm','2309.06180'),('sglang_paper','2312.07104'),('sarathi','2403.02310'),('distserve','2401.09670'),('mooncake','2407.00079'),('servegen','2505.09999'),('kimi_linear','2510.26692'),('fastweights','2102.11101'),('gla','2312.06635'),('gated_delta','2412.06464'),('delta_parallel','2406.06484'),('mamba2','2405.21060'),('flashattention2','2307.08691'),('flashattention3','2407.08608'),('cacpu','2610.38809'),('sme','2606.16332'),('sparamx','2502.12444'),('damp','2608.27513')]
def fetch(item):
 key,arxiv=item;path=DEST/(key+'.pdf');attempts=[]
 if path.exists() and path.read_bytes().startswith(b'%PDF-'):attempts.append(dict(status='reused'))
 else:
  for attempt in range(3):
   url='https://arxiv.org/pdf/'+arxiv if attempt!=1 else 'https://export.arxiv.org/pdf/'+arxiv
   try:
    req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 (academic literature review)'})
    with urllib.request.urlopen(req,timeout=25) as resp:raw=resp.read();final=resp.url;status=resp.status
    assert raw.startswith(b'%PDF-'),'Not a PDF'
    path.write_bytes(raw);attempts.append(dict(attempt=attempt+1,url=url,status=status,final_url=final,bytes=len(raw)));break
   except Exception as exc:
    attempts.append(dict(attempt=attempt+1,url=url,error=str(exc)))
    if attempt<2:time.sleep(1)
 if not path.exists():return dict(key=key,arxiv=arxiv,complete=False,attempts=attempts)
 text=DEST/(key+'.txt');subprocess.run(['pdftotext','-layout',str(path),str(text)],check=True)
 content=text.read_text();pages=[p for p in content.split('\f') if p.strip()]
 (DEST/(key+'_opening.txt')).write_text('\n'.join(pages[:2]))
 return dict(key=key,arxiv=arxiv,complete=True,attempts=attempts,pdf=str(path.relative_to(ROOT)),text=str(text.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),text_sha256=hashlib.sha256(text.read_bytes()).hexdigest(),pages=len(pages),review='opening and targeted mechanism sections to be read; download is not itself full review')
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
 results=list(pool.map(fetch,papers))
receipt=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),records=results,complete=all(z['complete'] for z in results))
(OUT/'retrieval.json').write_text(json.dumps(receipt,indent=2)+'\n')
for z in results:print(z['key'],'complete',z['complete'],'pages',z.get('pages'),'attempts',z['attempts'],flush=True)
