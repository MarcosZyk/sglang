"""Check the delivered, uninstrumented include and the reuse=false path."""
from pathlib import Path
import os,json,hashlib,sys
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/intra_head_allocation_fix_20261202"
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
cpus=cpus_for(64);os.sched_setaffinity(0,cpus)
os.environ["OMP_NUM_THREADS"]="64";os.environ["MKL_NUM_THREADS"]="64"
for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY"):os.environ.pop(key,None)
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
torch.ops.load_library(str(HERE/"legacy_core/kda_head_diagnostic_20261201.so"))
torch.ops.load_library(str(ROOT/".cache/torch_extensions/kda_head_reuse_plain_20261202/kda_head_reuse_plain_20261202.so"))
old=torch.ops.kda_head_diagnostic;plain=torch.ops.kda_head_reuse_plain
torch.manual_seed(1202042);rows=[]
for lengths,indices,H in (([17],[0],2),([33],[0],2),([257],[0],32),
                          ([33,257],[0,1],4),([0,257,33],[0,1,-1],4)):
    T=sum(lengths)
    mixed=torch.randn(T,3*H*128).bfloat16()
    q,k,v=(mixed.narrow(1,n*H*128,H*128).view(T,H,128) for n in range(3))
    g=-torch.rand(T,H,128)*0.1;beta=torch.rand(T,H)
    cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
    idx=torch.tensor(indices,dtype=torch.int32)
    initial=torch.randn(3,H,128,128)*0.01
    for pv,W,scope,mode in ((1,1,0,1),(2,1,0,1),(2,8,0,2),(4,8,0,2),(2,8,0,0),(2,8,1,0)):
        for reuse in (False,True):
            state=initial.clone();refstate=initial.clone()
            ref,_=old.prefill(q,k,v,g,beta,refstate,idx,cu,32,pv,W,scope,mode,0,True)
            out,_=plain.prefill(q,k,v,g,beta,state,idx,cu,32,pv,W,scope,mode,0,reuse)
            assert torch.equal(ref,out) and torch.equal(refstate,state),(lengths,pv,W,scope,mode,reuse)
            rows.append({"lengths":lengths,"indices":indices,"heads":H,"pv":pv,"W":W,"scope":scope,"mode":mode,
                "reuse":reuse,"output_bitwise":True,"state_bitwise":True})
result={"complete":True,"comparisons":len(rows),"rows":rows,
    "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/"delivery_validation.json").write_text(json.dumps(result,indent=2)+"\n")
print("DELIVERED_INCLUDE_VALIDATED",len(rows),flush=True)
