"""Independent untimed byte oracle for actual softplus branch; CPU30 only."""
from pathlib import Path
import ast,datetime,fcntl,hashlib,json,os
import torch
ROOT=Path("/workspace")
OUT=ROOT/"reports/kda_system/preparation_softplus_materialization_20261110"
WORKER=ROOT/"research/kda_system/preparation_softplus_materialization_worker.py"
RUNTIME=ROOT/"research/kda_system/flow_model_v10_runtime.py"
PLAN=ROOT/"reports/kda_system/flow_model_v10_20261110/plan.json"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bits(x):return x.contiguous().view(torch.uint8)
def tensor_sha(x):return hashlib.sha256(bits(x).numpy().tobytes()).hexdigest()
def exact(a,b):return a.dtype==b.dtype and a.shape==b.shape and torch.equal(bits(a),bits(b))
def functions(path,names):
 source=path.read_text();tree=ast.parse(source)
 chosen=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in names]
 assert {n.name for n in chosen}==set(names)
 module=ast.Module(body=chosen,type_ignores=[])
 namespace={"torch":torch}
 exec(compile(ast.fix_missing_locations(module),str(path), "exec"),namespace)
 return {n:namespace[n] for n in names}
def parameters(kind):
 H,D=32,128
 if kind==0:
  gen=torch.Generator().manual_seed(443311)
  A=torch.linspace(-3,3,H)
  bias=torch.randn(H,D,generator=gen)*2
 else:
  vals=torch.tensor([0.,-0.,1e-40,-1e-40,1e-38,-1e-38,1e-4,-1e-4,
                     1.,-1.,10.,-10.,20.,-20.,1e30,-1e30,3e38,-3e38])
  bias=vals.repeat((H*D+len(vals)-1)//len(vals))[:H*D].reshape(H,D).contiguous()
  logs=torch.tensor([-150.,-100.,-90.,-20.,-1.,0.,1.,10.,20.,80.,90.])
  A=logs.repeat((H+len(logs)-1)//len(logs))[:H].contiguous()
 return A,bias
def check_case(name,raw,kind,helper,worker):
 T=raw.numel()//4096;A,bias=parameters(kind)
 before=[tensor_sha(x) for x in (raw,A,bias)]
 expected,flag=helper(raw,T,32,A_log=A,dt_bias=bias,lower_bound=None,method="original")
 actual,changed=helper(raw,T,32,A_log=A,dt_bias=bias,lower_bound=None,method="materialization")
 assert not flag and changed
 bad=(expected.view(torch.int32)!=actual.view(torch.int32)).flatten().nonzero().flatten()
 fresh,_=helper(raw,T,32,A_log=A,dt_bias=bias,lower_bound=None,method="materialization")
 ownership=(actual.untyped_storage().data_ptr()!=raw.untyped_storage().data_ptr() and
            fresh.untyped_storage().data_ptr()!=actual.untyped_storage().data_ptr())
 assert exact(actual,fresh)
 unchanged=before==[tensor_sha(x) for x in (raw,A,bias)]
 worker_match=None
 if raw.dtype==torch.bfloat16:
  gen=torch.Generator().manual_seed(38814+T)
  beta=torch.randn(T,32,generator=gen).to(torch.bfloat16)
  idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,T],dtype=torch.int32)
  wref=worker["prepare"](raw,beta,A,bias,idx,cu,T)
  wcand=worker["inplace"](raw,beta,A,bias,idx,cu,T)
  worker_match=exact(wref[0],wcand[0]) and exact(wref[0],expected[0]) and all(
   exact(x,y) if isinstance(x,torch.Tensor) else x==y for x,y in zip(wref,wcand))
  assert before==[tensor_sha(x) for x in (raw,A,bias)]
 examples=[]
 for flat in bad[:8].tolist():
  t=flat//4096;h=(flat//128)%32;d=flat%128
  examples.append(dict(index=[t,h,d],expected_bits=int(expected.view(torch.int32)[0,t,h,d]),
                       actual_bits=int(actual.view(torch.int32)[0,t,h,d])))
 return dict(name=name,T=T,dtype=str(raw.dtype),shape=list(raw.shape),strides=list(raw.stride()),
  storage_offset=raw.storage_offset(),parameter_case=kind,elements=actual.numel(),
  bit_mismatches=bad.numel(),bitwise_equal=bad.numel()==0,input_unchanged=unchanged,
  fresh_nonalias_output=ownership,worker_and_runtime_bitwise=worker_match,
  expected_nan=int(expected.isnan().sum()),expected_inf=int(expected.isinf().sum()),
  expected_zero=int((expected==0).sum()),expected_sha256=tensor_sha(expected),
  actual_sha256=tensor_sha(actual),examples=examples)
def main():
 assert Path("/.dockerenv").exists() and os.sched_getaffinity(0)=={30}
 assert not os.environ.get("LD_PRELOAD")
 lock=(ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+")
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
 plan=json.loads(PLAN.read_text())
 # Retain the runtime source hash across this independent leaf-function check.
 runtime_before=sha(RUNTIME);worker_before=sha(WORKER);plan_before=sha(PLAN)
 helper=functions(RUNTIME,["_prepare_gate"])["_prepare_gate"]
 worker=functions(WORKER,["prepare","inplace"])
 assert "torch.mul(negative_factor,gate,out=gate)" in WORKER.read_text()
 records=[];gen=torch.Generator().manual_seed(41322026)
 for dtype in [torch.bfloat16,torch.float32]:
  for T in [1,4,37]:
   raw=(torch.randn(T,4096,generator=gen)*4).to(dtype)
   records.append(check_case(f"model_flat_contiguous_{dtype}_T{T}",raw,0,helper,worker))
   base=(torch.randn(T+2,4096+17,generator=gen)*4).to(dtype)
   records.append(check_case(f"model_flat_offset_tokenstride_{dtype}_T{T}",base[1:T+1,3:4099],0,helper,worker))
   base=(torch.randn(T+2,2*4096+13,generator=gen)*4).to(dtype)
   records.append(check_case(f"model_flat_channel2_{dtype}_T{T}",base[1:T+1,2:8194:2],0,helper,worker))
  row=torch.randn(1,4096,generator=gen).to(dtype)
  records.append(check_case(f"expanded_token_{dtype}",row.expand(7,4096),1,helper,worker))
  ch=torch.randn(7,1,generator=gen).to(dtype)
  records.append(check_case(f"expanded_channel_{dtype}",ch.expand(7,4096),1,helper,worker))
 # Exhaust all BF16 patterns, including NaN payloads, infinities and signed zeros.
 allbits=torch.arange(65536,dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
 raw=allbits.reshape(16,4096)
 for kind in [0,1]:
  records.append(check_case(f"all_65536_bf16_patterns_parameters{kind}",raw,kind,helper,worker))
 # Cross each extreme raw value with every head's factor and channel bias.
 vals=torch.tensor([0.,-0.,1e-40,-1e-40,1e-38,-1e-38,1e-4,-1e-4,
                    1.,-1.,10.,-10.,19.999998,20.,20.000002,-20.,
                    -88.,-100.,1e30,-1e30,3e38,-3e38,float("inf"),
                    -float("inf"),float("nan"),-float("nan")],dtype=torch.float32)
 for dtype in [torch.bfloat16,torch.float32]:
  for kind in [0,1]:
   records.append(check_case(f"extreme_cross_{dtype}_parameters{kind}",vals.to(dtype).reshape(-1,1).expand(-1,4096),kind,helper,worker))
 # Signed NaN payloads and signaling patterns in FP32.
 patterns=torch.tensor([0x7fc00001,0x7fc12345,0x7f800001,0xffc00001,
                        0xffc12345,0xff800001,0,0x80000000],dtype=torch.int64).to(torch.uint32)
 raw=patterns.view(torch.float32).reshape(-1,1).expand(-1,4096)
 records.append(check_case("fp32_nan_payloads_and_signedzeros",raw,1,helper,worker))
 assert sha(RUNTIME)==runtime_before and sha(WORKER)==worker_before and sha(PLAN)==plan_before
 passed=all(r["bitwise_equal"] and r["input_unchanged"] and r["fresh_nonalias_output"] and
            r["worker_and_runtime_bitwise"] is not False for r in records)
 result=dict(complete=True,passed=passed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
  scope="Untimed synthetic raw-byte oracle of actual softplus branch; AST-loaded leaf functions only, no runtime install/model/timing",
  affinity=[30],torch_threads=1,torch_interop_threads=1,torch_version=torch.__version__,
  gate_branch="unbounded_softplus",lower_bound=None,exhaustive_bf16_bit_patterns=65536,
  total_elements=sum(r["elements"] for r in records),records=records,
  hashes={str(p.relative_to(ROOT)):sha(p) for p in [WORKER,RUNTIME,PLAN,Path(__file__)]},
  no_frozen_source_plan_or_binary_changes=True)
 OUT.mkdir(parents=True,exist_ok=True);target=OUT/"BYTE_ORACLE.json"
 assert not target.exists(),"Do not overwrite independent oracle receipt"
 target.write_text(json.dumps(result,indent=2)+"\n")
 print(json.dumps(dict(complete=True,passed=passed,cases=len(records),elements=result["total_elements"],
                       mismatches=sum(r["bit_mismatches"] for r in records),
                       report=str(target.relative_to(ROOT)))))
 assert passed,"Softplus byte oracle failed; inspect independent receipt"
if __name__=="__main__":main()
