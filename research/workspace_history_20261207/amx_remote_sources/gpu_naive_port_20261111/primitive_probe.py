from pathlib import Path
import datetime,json,os,torch
assert Path("/.dockerenv").exists()
torch.set_num_threads(1);torch.set_grad_enabled(False)
from torch.utils.cpp_extension import load
R=Path("/workspace");S=R/"research/kda_system/gpu_naive_port_20261111";B=R/".cache/torch_extensions/kda_primitive_probe_20261111";B.mkdir(exist_ok=True,parents=True)
load(name="kda_primitive_probe",sources=[str(S/"primitive_probe.cpp")],build_directory=str(B),extra_cflags=["-O2"],is_python_module=False,verbose=True)
rows=[]
for N in [16,32,64,128]:
 a=torch.randn(16,128).bfloat16();b=torch.randn(128,N).bfloat16();expected=a.float()@b.float()
 row=dict(N=N,ldout=N,ldb=N)
 try:
  got=torch.ops.kda_primitive_probe.forward(a,b,N,N)
  row.update(passed=bool(torch.allclose(got,expected,rtol=1e-5,atol=1e-4)),relative_rms=float((got-expected).square().mean().sqrt()/expected.square().mean().sqrt()))
 except RuntimeError as exc:row.update(passed=False,error=str(exc))
 rows.append(row);print(row,flush=True)
assert all(x["passed"] for x in rows[:3]) and "packing B object" in rows[-1]["error"]
(R/"reports/kda_system/gpu_naive_port_20261111/primitive_probe_matched.json").write_text(json.dumps(dict(complete=True,rows=rows,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope="Primitive API legality, not performance"),indent=2)+"\n")
