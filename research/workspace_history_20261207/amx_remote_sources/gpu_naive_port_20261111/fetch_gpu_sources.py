from pathlib import Path
import base64,hashlib,json,urllib.request
assert Path("/.dockerenv").exists()
R=Path("/workspace");O=R/"reports/kda_system/gpu_naive_port_20261111";O.mkdir(parents=True,exist_ok=True)
A=R/"reports/kda_system/sglang_v0524_cpu_kda_20261111"
tree=json.loads((A/"v0523_tree.json").read_text())["tree"]
commit="297e54fd105e974cdf401e5b4d20253a22c16f90"
wanted=["python/sglang/kernels/ops/attention/fla/"+x for x in ["kda.py","chunk_intra.py","chunk_intra_token_parallel.py","chunk_delta_h.py","fused_recurrent.py","l2norm.py","cumsum.py"]]
receipts=[]
for name in wanted:
 item=next(row for row in tree if row["path"]==name);url="https://api.github.com/repos/sgl-project/sglang/git/blobs/"+item["sha"]
 req=urllib.request.Request(url,headers={"User-Agent":"AMX-KDA-naive-port"})
 for attempt in range(4):
  try:
   with urllib.request.urlopen(req,timeout=20) as response:body=response.read()
   obj=json.loads(body);data=base64.b64decode(obj["content"]);break
  except Exception as exc:
   print("GPU source retry",name,attempt,type(exc).__name__,flush=True)
   if attempt==3:raise
 assert hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()==item["sha"]
 p=O/"gpu_sources"/name
 if p.exists():assert p.read_bytes()==data
 else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
 receipts.append(dict(path=name,commit=commit,url=url,sha256=hashlib.sha256(data).hexdigest(),git_blob_sha=item["sha"]))
(O/"GPU_SOURCE_RECEIPT.json").write_text(json.dumps(dict(complete=True,commit=commit,sources=receipts),indent=2)+"\n")
print("GPU SOURCE SNAPSHOTS VERIFIED",len(receipts),commit,flush=True)
