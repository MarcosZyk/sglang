"""Download only selected CPU/KDA sources from pinned official commits."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,time,urllib.request,urllib.error,re
assert Path("/.dockerenv").exists()
R=Path("/workspace");O=R/"reports/kda_system/sglang_v0524_cpu_kda_20261111"
identities=json.loads((O/"SOURCE_TREE_RECEIPT.json").read_text())["identities"]
selected={
"python/sglang/__init__.py",
"python/sglang/version.py",
"python/sglang/srt/layers/attention/linear/kernels/kda_triton.py",
"python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py",
"python/sglang/srt/layers/attention/linear/kda_backend.py",
"python/sglang/kernels/aot/csrc/cpu/mamba/fla.cpp",
"python/sglang/kernels/aot/csrc/cpu/torch_extension_cpu.cpp",
"python/sglang/srt/models/kimi_linear.py",
"test/registered/cpu/test_mamba.py",
"docs/platforms/cpu.rst",
"docs/platforms/cpu.md",
}
jobs=[]
for identity in identities:
 label=identity["label"];sha=identity["commit"]
 tree=json.loads((O/(label+"_tree.json")).read_text())["tree"]
 for row in tree:
  path=row["path"]
  if row["type"]!="blob":continue
  if path in selected or (path.endswith("/mamba.py") and ("sgl_kernel" in path or "/aot/" in path)):
   jobs.append(dict(label=label,commit=sha,path=path,git_blob_sha=row["sha"]))
def fetch(job):
 url="https://raw.githubusercontent.com/sgl-project/sglang/"+job["commit"]+"/"+job["path"]
 target=O/"sources"/job["label"]/job["path"]
 attempts=[]
 for attempt in range(1,4):
  try:
   request=urllib.request.Request(url,headers={"User-Agent":"AMX-KDA-source-audit"})
   with urllib.request.urlopen(request,timeout=12) as response:data=response.read();status=response.status
   blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
   assert blob==job["git_blob_sha"],"Raw source does not match pinned tree: "+job["path"]
   if target.exists():raise RuntimeError("Preserve existing source: "+str(target))
   target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
   return dict(complete=True,**job,url=url,status=status,sha256=hashlib.sha256(data).hexdigest(),git_blob_verified=True,path_saved=str(target.relative_to(R)),attempts=attempts)
  except Exception as e:
   attempts.append(dict(attempt=attempt,error_type=type(e).__name__,error=str(e)))
   if isinstance(e,urllib.error.HTTPError) and e.code==404:break
   if attempt<3:time.sleep(.5*attempt)
 return dict(complete=False,**job,url=url,attempts=attempts)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:results=list(pool.map(fetch,jobs))
receipt=dict(complete=all(row["complete"] for row in results),checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),sources=results,scope="Pinned source review only; no replacement, build or installation of SGLang")
(O/"PINNED_SOURCE_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps(dict(complete=receipt["complete"],files=len(results),failed=[row for row in results if not row["complete"]]),indent=2))
for row in results:
 if not row["complete"]:continue
 path=row["path"];text=(R/row["path_saved"]).read_text()
 if path.endswith(("version.py","__init__.py")):
  lines=[line for line in text.splitlines() if "version" in line.lower()]
 elif path.endswith(("kda_triton.py","gdn_triton.py")):
  lines=[str(i)+":"+line for i,line in enumerate(text.splitlines(),1) if re.search(r'is_cpu|chunk_kda|_cpu|class .*Kernel|from .*fla',line)]
 elif path.endswith(("fla.cpp","torch_extension_cpu.cpp","mamba.py","test_mamba.py")):
  lines=[str(i)+":"+line for i,line in enumerate(text.splitlines(),1) if re.search(r'kda|is_kda|chunk_gated|fused_sigmoid|gating|TORCH_CHECK.*g\.',line,re.I)]
 else:continue
 print(json.dumps(dict(label=row["label"],path=path,selected_lines=lines[:60]),ensure_ascii=False),flush=True)
