"""Docker-only, pinned single-core warm primitive sweep; allocation excluded."""
from pathlib import Path
import argparse,hashlib,json,os,random,statistics,datetime
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);args=p.parse_args()
os.sched_setaffinity(0,{8});os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
torch.manual_seed(args.seed)
B=Path("/workspace/.cache/torch_extensions/kda_consume_size_probe_20261202")
torch.ops.load_library(str(B/"kda_consume_size_probe_20261202.so"))
op=torch.ops.kda_consume_size_probe
rng=random.Random(args.seed);rows=[];validations=[]
def timed(fn):
    trial=fn(30)
    repeats=max(100,min(20000,int(8/max(trial,1e-6))))
    samples=[fn(repeats) for _ in range(5)]
    return {"ms":statistics.median(samples),"samples_ms":samples,"repeats":repeats,
            "spread":(max(samples)-min(samples))/statistics.median(samples)}
def pack(b):return b.view(b.shape[0]//2,2,b.shape[1]).permute(0,2,1).contiguous().view_as(b)
shapes=[(c,r) for c in [16,32,64,128,256] for r in [32,64,128]]
rng.shuffle(shapes)
for C,R in shapes:
    for stage,M,N,K,add in [("incoming",2*C,R,128,False),("readout",C,R,C,True),("outgoing",R,128,C,True)]:
        a=(torch.randn(M,K)*.05).bfloat16();bd=(torch.randn(K,N)*.05).bfloat16();b=pack(bd)
        out=torch.empty(M,N);op.gemm(a,b,out,M,N,K,False,1)
        reference=a.float()@bd.float()
        error=(out-reference).abs().max().item()
        assert torch.allclose(out,reference,atol=2e-5,rtol=3e-4),(stage,C,R,error)
        validations.append({"type":"gemm","C":C,"R":R,"stage":stage,"max_abs_error":error})
        out.zero_()
        row=timed(lambda n:op.gemm(a,b,out,M,N,K,add,n))
        footprint=2*(M*K+K*N)+4*M*N
        traffic=2*(M*K+K*N)+(8 if add else 4)*M*N
        row.update(stage=stage,C=C,R=R,shape=[M,N,K],physical_bytes=footprint,
                   ideal_operand_bytes=traffic,flops=2*M*N*K,ns_per_token=row["ms"]*1e6/C,
                   gflops=2*M*N*K/row["ms"]/1e6)
        rows.append(row)
    A=(torch.randn(C,C)*.015).tril(-1);inter=torch.randn(C,R)*.05
    values=(torch.randn(C,32,128)*.1).bfloat16();beta=torch.rand(C,32)
    d1=torch.empty(C,R);d2=torch.empty_like(d1)
    op.triangular(A,inter,values,beta,d1,C,R,32,1,1)
    op.triangular(A,inter,values,beta,d2,C,R,32,2,1)
    assert torch.equal(d1.view(torch.int32),d2.view(torch.int32)),(C,R)
    ref=torch.empty_like(d1)
    for i in range(C):
        ref[i]=beta[i,0]*(values[i,0,:R].float()-inter[i])
        if i:ref[i]-=A[i,:i]@ref[:i]
    assert torch.allclose(d1,ref,rtol=2e-5,atol=2e-6),(C,R)
    validations.append({"type":"solve_grouped_bitwise","C":C,"R":R,"exact":True})
    # Same tensor addresses for both versions. Alternate order to control drift.
    for group in rng.sample([1,2],2):
        row=timed(lambda n:op.triangular(A,inter,values,beta,d1,C,R,32,group,n))
        f=C*(C-1)*R+3*C*R
        row.update(stage="solve"+str(group),C=C,R=R,flops=f,gflops=f/row["ms"]/1e6,
                   ns_per_token=row["ms"]*1e6/C,physical_bytes=4*C*C+8*C*R+2*C*R+4*C)
        rows.append(row)
    for mode,stage in enumerate(["state_pack","delta_pack","delta_transpose","state_decay","output_write"]):
        shape=(R,128) if mode in (0,3) else (C,R)
        inp=torch.randn(*shape);tail=torch.ones(128)
        out=torch.empty((128,R) if mode==0 else (R,C) if mode==2 else (C,32,128) if mode==4 else (C,R),dtype=torch.bfloat16)
        row=timed(lambda n:op.transform(inp,out,tail,C,R,mode,32,n))
        row.update(stage=stage,C=C,R=R,ns_per_token=row["ms"]*1e6/C)
        rows.append(row)
    print("SHAPE_DONE",args.seed,C,R,flush=True)
cache={}
for d in sorted(Path("/sys/devices/system/cpu/cpu8/cache").glob("index*")):
    cache[d.name]={name:(d/name).read_text().strip() for name in ["level","type","size","coherency_line_size","number_of_sets","ways_of_associativity"]}
result={"scope":"single-core warm isolated consume primitives; not pipeline or serving",
 "utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"seed":args.seed,"cpu":8,"cache":cache,
 "receipt":json.loads((B/"receipt.json").read_text()),"runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
 "rows":rows,"validations":validations,"limits":["warm identical pointers","no preparation or phase switches","not an empirical peak-FLOPS saturation proof","solve1 is isolated templated equivalent, not production integration"]}
dest=Path("/workspace/reports/kda_system/consumption_size_study_20261202");dest.mkdir(parents=True,exist_ok=True)
(dest/f"primitives_seed{args.seed}.json").write_text(json.dumps(result,indent=2)+"\n")
print("PRIMITIVES_COMPLETE",args.seed,flush=True)
