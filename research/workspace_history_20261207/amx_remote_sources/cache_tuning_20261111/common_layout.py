"""One backing allocation isolates Delta row stride from allocator placement."""
from common_v3 import *
def setup_layout(cores):
 torch,trace,receipt,cpus=setup_v3(cores)
 build=json.loads((O/"BUILD_LAYOUT_PROBE.json").read_text());assert build["complete"]
 for name,h in build["hashes"].items():assert sha(R/name)==h,name
 torch.ops.load_library(str(R/build["binary"]))
 receipt["layout_build_sha256"]=sha(O/"BUILD_LAYOUT_PROBE.json")
 return torch,trace,receipt,cpus
def layout_case(torch,trace,C,nonzero=False):
 tensors=[trace[x][:C].contiguous() for x in ["q","k","v","g","beta"]]
 q,k,v,g,beta=tensors;H=q.shape[1]
 a=torch.ops.kda_layout_probe.prepare(q,k,g,beta)
 torch.manual_seed(2026111137+C)
 inter=torch.randn(H,C,128)*.01 if nonzero else torch.zeros(H,C,128)
 # Every layout/panel uses these same allocations and per-head base addresses.
 scratch=torch.zeros(H,C*144+16)
 pointers={name:dict(address=x.data_ptr(),modulo4096=x.data_ptr()%4096) for name,x in
           [("a",a),("inter",inter),("v",v),("beta",beta),("scratch",scratch)]}
 pointers["scratch"].update(head_stride_bytes=scratch.stride(0)*4,
     each_head_modulo4096=[(scratch.data_ptr()+h*scratch.stride(0)*4)%4096 for h in range(H)])
 assert scratch.data_ptr()%64==0 and scratch.stride(0)*4%64==0
 def run(ld,panel,iterations):
  return torch.ops.kda_layout_probe.solve(a,inter,v,beta,scratch,ld,panel,iterations)
 def view(ld):return torch.stack([scratch[h,:C*ld].view(C,ld)[:,:128] for h in range(H)])
 return dict(C=C,H=H,a=a,inter=inter,v=v,beta=beta,scratch=scratch,pointers=pointers,run=run,view=view)
def validate_layout_case(torch,w,oracle=True):
 w["run"](128,128,1);expected=w["view"](128).clone();checks=[]
 for ld in [128,144]:
  for panel in [32,64,128]:
   for iterations in [1,64]:
    w["run"](ld,panel,iterations);got=w["view"](ld)
    result=error(torch,got,expected)
    assert result["finite"] and result["bitwise"],(ld,panel,iterations,result)
    checks.append(dict(ld=ld,panel=panel,iterations=iterations,error=result))
 independent=None
 if oracle:
  C=w["C"];a=w["a"].double()+torch.eye(C,dtype=torch.float64)
  rhs=w["beta"].T.double().unsqueeze(-1)*(w["v"].permute(1,0,2).double()-w["inter"].double())
  ref=torch.linalg.solve_triangular(a,rhs,upper=False,unitriangular=True)
  independent=error(torch,expected,ref)
  assert independent["finite"] and independent["normalized_rms"]<1e-4,independent
 return dict(checks=checks,independent_FP64_triangular_solve=independent)
