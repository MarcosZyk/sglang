from pathlib import Path
import hashlib,json,os,shutil,urllib.request
assert Path("/.dockerenv").exists()
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_20261111";O=R/"reports/kda_system/gpu_naive_port_20261111"
V=O/"prototype_v1";V.mkdir(exist_ok=True)
files=[S/"kda_gpu_port.cpp",S/"build.py",S/"validate.py",O/"build.json",R/".cache/torch_extensions/kda_gpu_port_20261111/kda_gpu_port.so",R/"reports/kda_system/gpu_naive_port_validation_20261111.log"]
for p in files:
 dest=V/p.name
 if dest.exists():assert dest.read_bytes()==p.read_bytes(),p
 else:shutil.copyfile(p,dest)
for p in O.glob("validation_*.json"):
 dest=V/p.name
 if not dest.exists():shutil.copyfile(p,dest)
import torch
torch.set_num_threads(1)
commit=torch.version.git_version
url="https://raw.githubusercontent.com/pytorch/pytorch/"+commit+"/aten/src/ATen/native/CPUBlas.cpp"
dest=O/"torch_CPUBlas.cpp"
if not dest.exists():
 import base64
 api="https://api.github.com/repos/pytorch/pytorch/contents/aten/src/ATen/native/CPUBlas.cpp?ref="+commit
 failure=None
 for attempt in range(4):
  try:
   request=urllib.request.Request(api,headers={"User-Agent":"AMX-research-source-audit"})
   with urllib.request.urlopen(request,timeout=20) as f:body=json.load(f)
   dest.write_bytes(base64.b64decode(body["content"]));break
  except Exception as exc:failure=exc;print("fetch_retry",attempt,type(exc).__name__,flush=True)
 if not dest.exists():raise failure
(O/"TORCH_PRIMITIVE_RECEIPT.json").write_text(json.dumps(dict(torch_version=torch.__version__,torch_commit=commit,url=url,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),indent=2)+"\n")
s=dest.read_text().splitlines()
for i,line in enumerate(s):
 if ("packing B object" in line or line.startswith("void pack(")):
  print("CPUBlas.cpp",i+1);print("\n".join(s[max(0,i-60):i+65]))
p=O/"gpu_sources/python/sglang/kernels/ops/attention/fla"
for name in ["chunk_intra.py","chunk_delta_h.py","fused_recurrent.py","kda.py"]:
 s=(p/name).read_text().splitlines()
 print("GPU FUNCTIONS",name,[(i+1,l) for i,l in enumerate(s) if l.startswith("def ")])
 if name=="chunk_intra.py":print("\n".join(s[:80]))
