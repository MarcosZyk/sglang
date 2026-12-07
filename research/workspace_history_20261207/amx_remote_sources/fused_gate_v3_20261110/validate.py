"""Untimed CPU30 bitwise oracle check. No benchmark clocks or model run."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os
import torch

ROOT=Path("/workspace")
SRC=ROOT/"research/kda_system/fused_gate_v3_20261110"
OUT=ROOT/"reports/kda_system/fused_gate_v3_20261110"
NAME="kda_fused_gate_probe_v3_20261110"
LIB=ROOT/".cache/torch_extensions"/NAME/(NAME+".so")
H,D=32,128
FROZEN={
 "research/kda_system/kda_flow.cpp":"c1a0aab3626bef61b04499cb774539de85c3495d06d13d043158bb3e5c986560",
 "research/kda_system/kda_flow_pool.inc":"0316142b4b9f7d20b9823b8cf24ad897bd56e77d390932897e63042d17eabb4c",
 ".cache/torch_extensions/kda_flow/kda_flow.so":"ba56825866c04afeba14ac641ead415640443a10934a26f33d2d48c611b3a597",
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def tensor_sha(x):
 return hashlib.sha256(x.detach().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
def check():
 for rel,h in FROZEN.items():assert sha(ROOT/rel)==h,rel
def reference(raw,bias,factor):
 # The factor is exp(A_log), computed by Torch once outside both arms.
 gate=raw.float().reshape(1,raw.shape[0],H,D)
 gate=gate+bias.float().reshape(1,1,H,D)
 gate=-5.0*torch.sigmoid(factor.reshape(1,1,H,1)*gate)
 return gate[0].contiguous()
def parameters(kind):
 gen=torch.Generator().manual_seed(91973+kind)
 if kind==0:
  bias=torch.randn((H,D),generator=gen,dtype=torch.float32)*2
  A_log=torch.linspace(-3,3,H,dtype=torch.float32)
 elif kind==1:
  values=torch.tensor([0.,-0.,1e-38,-1e-38,1e-4,-1e-4,1.,-1.,
                       10.,-10.,87.,-87.,1e30,-1e30,3e38,-3e38],dtype=torch.float32)
  bias=values.repeat(H*D//len(values)).reshape(H,D).contiguous()
  logs=torch.tensor([-100.,-90.,-70.,-20.,-10.,-2.,-1.,0.,1.,2.,4.,10.,20.,80.])
  A_log=logs.repeat((H+len(logs)-1)//len(logs))[:H].contiguous()
 else:
  values=torch.tensor([3e38,-3e38,0.,-0.,1e-38,-1e-38,1.,-1.])
  bias=values.repeat(H*D//len(values)).reshape(H,D).contiguous()
  logs=torch.tensor([-150.,-100.,-90.,0.,80.,-150.,0.,80.])
  A_log=logs.repeat(H//len(logs)).contiguous()
 return bias,A_log.exp().contiguous()
def check_case(name,raw,kind=0):
 assert raw.dtype==torch.bfloat16 and raw.shape[1:]==(H,D)
 bias,factor=parameters(kind)
 before=[tensor_sha(x) for x in (raw,bias,factor)]
 expected=reference(raw,bias,factor)
 actual=torch.ops.kda_fused_gate_probe_v3_20261110.gate(raw,bias,factor,-5.0)
 e,a=expected.view(torch.int32),actual.view(torch.int32)
 bad=(e!=a).flatten().nonzero().flatten()
 examples=[]
 for flat in bad[:8].tolist():
  t=flat//(H*D);h=(flat//D)%H;d=flat%D
  examples.append(dict(index=[t,h,d],raw=float(raw[t,h,d]),bias=float(bias[h,d]),
                       factor=float(factor[h]),expected=float(expected[t,h,d]),
                       actual=float(actual[t,h,d]),expected_bits=int(e[t,h,d]),
                       actual_bits=int(a[t,h,d])))
 nonalias=(actual.numel()==0 or
           actual.untyped_storage().data_ptr()!=raw.untyped_storage().data_ptr())
 unchanged=before==[tensor_sha(x) for x in (raw,bias,factor)]
 second=torch.ops.kda_fused_gate_probe_v3_20261110.gate(raw,bias,factor,-5.0)
 fresh=(actual.numel()==0 or
        second.untyped_storage().data_ptr()!=actual.untyped_storage().data_ptr())
 record=dict(name=name,shape=list(raw.shape),strides=list(raw.stride()),
             storage_offset=raw.storage_offset(),parameter_case=kind,
             elements=actual.numel(),bitwise_mismatches=bad.numel(),
             bitwise_equal=bad.numel()==0,input_unchanged=unchanged,
             contiguous=actual.is_contiguous(),fresh_nonalias=nonalias and fresh,
             expected_nan=int(expected.isnan().sum()),expected_inf=int(expected.isinf().sum()),
             expected_sha256=tensor_sha(expected),actual_sha256=tensor_sha(actual),
             examples=examples)
 return record
def main():
 assert Path("/.dockerenv").exists()
 assert os.sched_getaffinity(0)=={30} and not os.environ.get("LD_PRELOAD")
 check()
 lock=(ROOT/"reports/servegen_evaluation/.pipeline.lock").open("a+")
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 torch.ops.load_library(str(LIB))
 records=[]
 gen=torch.Generator().manual_seed(7192026)
 for T in [0,1,4,7,8,9,17,127,1048,1286,4096]:
  raw=(torch.randn((T,H,D),generator=gen)*4).to(torch.bfloat16)
  records.append(check_case("random_contiguous_T"+str(T),raw))
 # Actual token/head noncompact strides and channel-stride fallback/offset.
 for T in [1,7,127]:
  base=torch.randn((T+2,H+3,D+11),generator=gen).to(torch.bfloat16)
  records.append(check_case("offset_token_head_T"+str(T),base[1:T+1,1:H+1,3:D+3]))
  base=torch.randn((T+2,H+2,2*D+5),generator=gen).to(torch.bfloat16)
  records.append(check_case("offset_channel2_T"+str(T),base[1:T+1,1:H+1,2:2*D+2:2]))
 # Expanded (zero-stride) inputs are legal, read-only, and independently stored.
 row=torch.randn((1,H,D),generator=gen).to(torch.bfloat16)
 records.append(check_case("expanded_token",row.expand(5,H,D)))
 channel=torch.randn((7,H,1),generator=gen).to(torch.bfloat16)
 records.append(check_case("expanded_channel",channel.expand(7,H,D)))
 # Exhaust all 65,280 finite BF16 bit patterns, including signed zeros/subnormals.
 bits=torch.arange(65536,dtype=torch.int32)
 finite=bits[(bits&0x7f80)!=0x7f80].to(torch.uint16).view(torch.bfloat16)
 n=((finite.numel()+H*D-1)//(H*D))*H*D
 data=torch.cat([finite,finite[:n-finite.numel()]])
 raw=data.reshape(-1,H,D)
 for kind in [0,1,2]:
  records.append(check_case("exhaustive_finite_bf16_parameters"+str(kind),raw,kind))
 # Place each adversarial raw near each selected bias/factor across head position.
 vals=torch.tensor([0.,-0.,1e-40,-1e-40,1e-38,-1e-38,1e-4,-1e-4,
                    1.,-1.,10.,-10.,80.,-80.,1e30,-1e30,3e38,-3e38],
                   dtype=torch.float32).to(torch.bfloat16)
 for kind in [1,2]:
  raw=vals.reshape(-1,1,1).expand(-1,H,D)
  records.append(check_case("extreme_finite_cross_parameters"+str(kind),raw,kind))
 # Shape/contract rejection is separate from numeric equality.
 rejects={}
 test=torch.zeros((1,H,D),dtype=torch.bfloat16);bias,factor=parameters(0)
 for label,args in {
  "wrong_bound":(test,bias,factor,-4.0),
  "wrong_raw_dtype":(test.float(),bias,factor,-5.0),
  "wrong_heads":(test[:,:31],bias,factor,-5.0),
  "wrong_factor_dtype":(test,bias,factor.double(),-5.0),
 }.items():
  try:torch.ops.kda_fused_gate_probe_v3_20261110.gate(*args)
  except RuntimeError:rejects[label]=True
  else:rejects[label]=False
 check()
 passed=all(r["bitwise_equal"] and r["input_unchanged"] and r["contiguous"] and
            r["fresh_nonalias"] for r in records) and all(rejects.values())
 result=dict(complete=True,passed=passed,
             utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             scope="Untimed synthetic bitwise validation only; no model/performance conclusions",
             affinity=[30],torch_threads=1,torch_interop_threads=1,
             torch_version=torch.__version__,finite_bf16_bit_patterns=finite.numel(),
             total_elements=sum(r["elements"] for r in records),
             contract_rejections=rejects,records=records,
             hashes={str(p.relative_to(ROOT)):sha(p) for p in
                     [SRC/"kda_fused_gate.cpp",SRC/"build.py",Path(__file__),LIB]},
             frozen_primary_unchanged=FROZEN)
 OUT.mkdir(parents=True,exist_ok=True)
 target=OUT/"validation.json"
 assert not target.exists(),"Do not overwrite a numerical receipt"
 target.write_text(json.dumps(result,indent=2,allow_nan=True)+"\n")
 print(json.dumps(dict(complete=True,passed=passed,cases=len(records),
                       mismatches=sum(r["bitwise_mismatches"] for r in records),
                       total_elements=result["total_elements"],
                       report=str(target.relative_to(ROOT)))))
 assert passed,"Bitwise gate validation failed; see receipt"
if __name__=="__main__":main()
