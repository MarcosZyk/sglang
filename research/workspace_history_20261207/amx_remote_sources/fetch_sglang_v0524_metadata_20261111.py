"""Fetch primary release/tag metadata without changing the installed SGLang."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,time,urllib.error,urllib.request
assert Path("/.dockerenv").exists(), "Docker required"
R=Path("/workspace")
O=R/"reports/kda_system/sglang_v0524_cpu_kda_20261111"
O.mkdir(parents=True,exist_ok=True)
queries={
"release_v0524":"https://api.github.com/repos/sgl-project/sglang/releases/tags/v0.5.24",
"release_latest":"https://api.github.com/repos/sgl-project/sglang/releases/latest",
"tag_v0524":"https://api.github.com/repos/sgl-project/sglang/git/ref/tags/v0.5.24",
"pypi_sglang_v0524":"https://pypi.org/pypi/sglang/0.5.24/json",
"pypi_sglang_cpu_v0524":"https://pypi.org/pypi/sglang-cpu/0.5.24/json",
}
def fetch(item):
 name,url=item
 records=[]
 for attempt in range(1,4):
  started=time.perf_counter()
  try:
   request=urllib.request.Request(url,headers={"User-Agent":"AMX-KDA-source-audit","Accept":"application/json"})
   with urllib.request.urlopen(request,timeout=12) as response:
    data=response.read();status=response.status
   target=O/(name+".json")
   if target.exists():
    raise RuntimeError("Preserve existing response: "+str(target))
   target.write_bytes(data)
   parsed=json.loads(data)
   record=dict(name=name,url=url,status=status,attempt=attempt,sha256=hashlib.sha256(data).hexdigest(),path=str(target.relative_to(R)),elapsed_s=time.perf_counter()-started)
   records.append(record)
   if name.startswith("release"):
    fields={k:parsed.get(k) for k in ["tag_name","published_at","prerelease","draft","html_url"]}
    fields["related_release_lines"]=[line for line in parsed.get("body","").splitlines() if any(term in line.lower() for term in ["kda","kimi","cpu","amx"])]
   elif name.startswith("tag"):
    fields={k:parsed.get(k) for k in ["ref","object"]}
   else:
    fields={k:parsed["info"].get(k) for k in ["name","version","requires_python"]}
   return dict(complete=True,**record,fields=fields,attempts=records)
  except urllib.error.HTTPError as e:
   records.append(dict(name=name,url=url,attempt=attempt,status=e.code,error=str(e),elapsed_s=time.perf_counter()-started))
   if e.code==404:break
  except Exception as e:
   records.append(dict(name=name,url=url,attempt=attempt,error_type=type(e).__name__,error=str(e),elapsed_s=time.perf_counter()-started))
  if attempt<3:time.sleep(.5*attempt)
 return dict(complete=False,name=name,url=url,attempts=records)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
 results=list(pool.map(fetch,queries.items()))
receipt=dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),queries=results,
             scope="Primary release/tag/package metadata only; installed container and benchmark sources unchanged")
(O/"RELEASE_METADATA_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
for result in results:print(json.dumps(result,ensure_ascii=False),flush=True)
