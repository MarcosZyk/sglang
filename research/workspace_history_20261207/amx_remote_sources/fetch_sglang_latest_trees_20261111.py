"""Freeze official release and main trees, resolving the annotated release tag."""
from pathlib import Path
import concurrent.futures,datetime,hashlib,json,time,urllib.request,urllib.error
assert Path("/.dockerenv").exists()
R=Path("/workspace");O=R/"reports/kda_system/sglang_v0524_cpu_kda_20261111"
receipts=[]
def fetch(name,url):
 target=O/(name+".json")
 if target.exists():raise RuntimeError("Preserve existing response: "+str(target))
 history=[]
 for attempt in range(1,4):
  try:
   req=urllib.request.Request(url,headers={"User-Agent":"AMX-KDA-source-audit","Accept":"application/json"})
   with urllib.request.urlopen(req,timeout=15) as response:data=response.read();status=response.status
   parsed=json.loads(data);target.write_bytes(data)
   row=dict(name=name,url=url,status=status,sha256=hashlib.sha256(data).hexdigest(),attempt=attempt,path=str(target.relative_to(R)),attempts=history)
   receipts.append(row);return parsed
  except Exception as e:
   history.append(dict(attempt=attempt,error_type=type(e).__name__,error=str(e)))
   if isinstance(e,urllib.error.HTTPError) and e.code==404:break
   if attempt<3:time.sleep(.5*attempt)
 raise RuntimeError(json.dumps(dict(name=name,url=url,attempts=history)))
tag=json.loads((O/"tag_v0523.json").read_text())
obj=tag["object"]
if obj["type"]=="tag":
 tag_obj=fetch("release_tag_object",obj["url"]);obj=tag_obj["object"]
assert obj["type"]=="commit"
release_sha=obj["sha"]
recent=json.loads((O/"tags_recent.json").read_text())
assert release_sha==next(row["commit"]["sha"] for row in recent if row["name"]=="v0.5.23")
main_sha=json.loads((O/"branch_main.json").read_text())["object"]["sha"]
targets=[("v0523",release_sha),("main",main_sha)]
def tree(item):
 name,sha=item
 result=fetch(name+"_tree","https://api.github.com/repos/sgl-project/sglang/git/trees/"+sha+"?recursive=1")
 assert result.get("truncated") is False,"Truncated source tree"
 relevant=[]
 for row in result["tree"]:
  path=row["path"]
  if row["type"]!="blob":continue
  low=path.lower()
  if ("cpu" in low and any(word in low for word in ["kda","gdn","delta","linear","mamba","extension","torch_binding","torch_bindings"])) or ("/linear/kernels/" in low and "kda" in low):
   relevant.append(path)
 print(json.dumps(dict(label=name,commit=sha,tree_entries=len(result["tree"]),relevant_paths=relevant),indent=2),flush=True)
 return dict(label=name,commit=sha,tree_sha=result["sha"],tree_truncated=result["truncated"])
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:identities=list(pool.map(tree,targets))
(O/"SOURCE_TREE_RECEIPT.json").write_text(json.dumps(dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),identities=identities,requests=receipts),indent=2)+"\n")
