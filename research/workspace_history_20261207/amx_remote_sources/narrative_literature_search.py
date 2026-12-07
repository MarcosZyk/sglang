"""Targeted novelty search; records coverage and failed retrievals."""
from pathlib import Path
import concurrent.futures,hashlib,html,json,re,time,urllib.parse,urllib.request
assert Path('/.dockerenv').exists()
OUT=Path('/workspace/reports/kda_system/narrative_literature_20261106');DEST=OUT/'search';DEST.mkdir(exist_ok=True)
queries=['"Kimi Delta Attention" "AMX"','"KDA" "AMX" kernel','"channel-wise" "AMX" attention','"Intel AMX" "linear attention"','"InfAMAX" pdf','"Kimi Delta Attention" optimization CPU']
def search(item):
 index,query=item;attempts=[];raw=None;url='https://www.bing.com/search?'+urllib.parse.urlencode({'q':query})
 for attempt in range(2):
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as response:raw=response.read()
   attempts.append(dict(attempt=attempt+1,status='retrieved',bytes=len(raw)));break
  except Exception as e:attempts.append(dict(attempt=attempt+1,error=str(e)));time.sleep(1)
 if raw is None:return dict(query=query,complete=False,attempts=attempts)
 path=DEST/f'query{index}.html';path.write_bytes(raw);text=raw.decode('utf-8','replace');chunks=re.findall(r'<li class="b_algo".*?</li>',text,re.S);results=[]
 for c in chunks:
  plain=html.unescape(re.sub(r'<[^>]+>',' ',c));plain=re.sub(r'\s+',' ',plain).strip();links=re.findall(r'<a[^>]+href="([^"]+)"',c)
  results.append(dict(text=plain,links=links))
 return dict(query=query,complete=True,attempts=attempts,results=results,sha256=hashlib.sha256(raw).hexdigest(),interpretation='Search snippets identify candidates only; operator/design claims require primary source inspection')
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(search,enumerate(queries)))
(OUT/'targeted_search.json').write_text(json.dumps(results,indent=2)+'\n')
for r in results:print(json.dumps(r,indent=2),flush=True)
