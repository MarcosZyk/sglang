"""Retry failed pinned raw-source downloads through GitHub's blob API."""
from pathlib import Path
import base64,concurrent.futures,datetime,hashlib,json,time,urllib.request,urllib.error,re
assert Path("/.dockerenv").exists()
R=Path("/workspace");O=R/"reports/kda_system/sglang_v0524_cpu_kda_20261111"
original=json.loads((O/"PINNED_SOURCE_RECEIPT.json").read_text())
failed=[row for row in original["sources"] if not row["complete"]]
def fetch(job):
 url="https://api.github.com/repos/sgl-project/sglang/git/blobs/"+job["git_blob_sha"]
 target=O/"sources"/job["label"]/job["path"];attempts=[]
 for attempt in range(1,4):
  try:
   req=urllib.request.Request(url,headers={"User-Agent":"AMX-KDA-source-audit","Accept":"application/json"})
   with urllib.request.urlopen(req,timeout=15) as response:body=response.read();status=response.status
   obj=json.loads(body);assert obj["encoding"]=="base64"
   data=base64.b64decode(obj["content"])
   digest=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
   assert digest==obj["sha"]==job["git_blob_sha"]
   if target.exists():raise RuntimeError("Preserve existing source: "+str(target))
   target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
   return dict(complete=True,label=job["label"],commit=job["commit"],path=job["path"],git_blob_sha=digest,url=url,status=status,sha256=hashlib.sha256(data).hexdigest(),git_blob_verified=True,path_saved=str(target.relative_to(R)),prior_raw_fetch_attempts=job["attempts"],attempts=attempts,response_sha256=hashlib.sha256(body).hexdigest())
  except Exception as e:
   attempts.append(dict(attempt=attempt,error_type=type(e).__name__,error=str(e)))
   if isinstance(e,urllib.error.HTTPError) and e.code in (403,404):break
   if attempt<3:time.sleep(.5*attempt)
 return dict(complete=False,label=job["label"],commit=job["commit"],path=job["path"],url=url,attempts=attempts)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(fetch,failed))
all_rows=[row for row in original["sources"] if row["complete"]]+results
receipt=dict(complete=all(row["complete"] for row in all_rows),checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources=all_rows,original_failed_fetch_receipt="PINNED_SOURCE_RECEIPT.json")
(O/"PINNED_SOURCE_COMPLETION_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(dict(complete=receipt["complete"],files=len(all_rows),failed=[row for row in results if not row["complete"]]),indent=2))
for row in results:
 if not row["complete"]:continue
 lines=(R/row["path_saved"]).read_text().splitlines()
 chosen=[str(i)+":"+line for i,line in enumerate(lines,1) if re.search(r'kda|is_kda|chunk_gated|fused_sigmoid|gating|TORCH_CHECK.*g\.|version',line,re.I)]
 print(json.dumps(dict(label=row["label"],path=row["path"],selected_lines=chosen[:70]),ensure_ascii=False),flush=True)
