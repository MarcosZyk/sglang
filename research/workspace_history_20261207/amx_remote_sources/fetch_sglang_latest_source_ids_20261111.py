"""Capture official current-release/main source identities for KDA CPU audit."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,time,urllib.error,urllib.request
assert Path("/.dockerenv").exists()
R=Path("/workspace");O=R/"reports/kda_system/sglang_v0524_cpu_kda_20261111"
queries={
"tag_v0523":"https://api.github.com/repos/sgl-project/sglang/git/ref/tags/v0.5.23",
"branch_main":"https://api.github.com/repos/sgl-project/sglang/git/ref/heads/main",
"tags_recent":"https://api.github.com/repos/sgl-project/sglang/tags?per_page=12",
"pypi_sglang_latest":"https://pypi.org/pypi/sglang/json",
"pypi_sglang_cpu_latest":"https://pypi.org/pypi/sglang-cpu/json",
}
def fetch(item):
 name,url=item;records=[]
 for attempt in range(1,4):
  try:
   request=urllib.request.Request(url,headers={"User-Agent":"AMX-KDA-source-audit","Accept":"application/json"})
   with urllib.request.urlopen(request,timeout=12) as response:data=response.read();status=response.status
   target=O/(name+".json")
   if target.exists():raise RuntimeError("Preserve existing response: "+str(target))
   target.write_bytes(data);parsed=json.loads(data)
   rec=dict(name=name,url=url,status=status,attempt=attempt,sha256=hashlib.sha256(data).hexdigest(),path=str(target.relative_to(R)))
   records.append(rec)
   if name.startswith("tag_") or name=="branch_main":fields={k:parsed.get(k) for k in ["ref","object"]}
   elif name=="tags_recent":fields=[dict(name=row["name"],commit=row["commit"]["sha"]) for row in parsed]
   else:
    fields=dict(name=parsed["info"]["name"],version=parsed["info"]["version"],releases_0524=[v for v in parsed["releases"] if "0.5.24" in v])
   return dict(complete=True,**rec,fields=fields,attempts=records)
  except urllib.error.HTTPError as e:
   records.append(dict(name=name,url=url,attempt=attempt,status=e.code,error=str(e)))
   if e.code==404:break
  except Exception as e:records.append(dict(name=name,url=url,attempt=attempt,error_type=type(e).__name__,error=str(e)))
  if attempt<3:time.sleep(.5*attempt)
 return dict(complete=False,name=name,url=url,attempts=records)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:results=list(pool.map(fetch,queries.items()))
(O/"LATEST_METADATA_RECEIPT.json").write_text(json.dumps(dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),queries=results),indent=2)+"\n")
for row in results:print(json.dumps(row,ensure_ascii=False),flush=True)
