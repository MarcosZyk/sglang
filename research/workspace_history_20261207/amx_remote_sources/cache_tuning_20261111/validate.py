"""Functional validation of every cache switch and all supported chunk tails."""
from pathlib import Path
import json
from common import *
torch,trace,receipt,cpus=setup(32)
checks=[];record=dict(complete=False,checks=checks,environment=receipt,scope="Numerical validation; timings here are not benchmark results.")
out=O/"VALIDATION.json";assert not out.exists();write(out,record)
def test(name,lengths,C,variants,balanced=False,heads=None,strided=False):
 w=workload(torch,trace,lengths,seed=19,heads=heads,nonzero=True,strided=strided)
 calls={"original":call(torch,w,32,"kda_flow",0,C,balanced)}
 calls.update({f"cache_v{v}":call(torch,w,32,"kda_cache",v,C,balanced) for v in variants})
 result=correctness(torch,w,calls)
 for arm,x in result.items():
  assert x["output"]["normalized_rms"]<1e-6 and x["state"]["normalized_rms"]<1e-6,(name,arm,x)
 checks.append(dict(name=name,lengths=lengths,chunk=C,heads=w["H"],head_provenance="Captured trained A3B layer0" if heads is None else "Synthetic head-count sensitivity: repeated captured A3B heads; not trained K3 operands",balanced=balanced,strided=strided,results=result))
 write(out,record);print("VALIDATED",name,C,len(variants),flush=True)
test("every_variant_reference",[65],64,list(range(16)))
test("every_variant_balanced",[17,63,129],64,list(range(16)),True)
tails=[0,1,16,17,31,32,33,63,64,65,127,128,129]
for C in [16,32,64,128]:test("all_tails",tails,C,[0,1,2,3,4,8,13,14,15],True)
test("noncontiguous_QKV",[32,63],32,[0,13,14],True,strided=True)
test("H96_shape",[65],32,[13,14],heads=96)
test("H96_shape_tail",[129],128,[13,14,15],heads=96)
for C,lengths,balanced in [(64,[129],False),(32,[17,65,129],True)]:
 w=workload(torch,trace,lengths,seed=7,nonzero=True);ops={x:call(torch,w,32,x,13 if x=="kda_cache" else 0,C,balanced) for x in ["kda_flow","kda_cache","kda_cache_profile"]}
 reset(w);expected=[ops["kda_flow"](i)[0].clone() for i in range(3)];es=w["state"].clone()
 results={}
 for name,op in ops.items():
  reset(w);got=[op(i)[0].clone() for i in range(3)];oe=error(torch,torch.stack(got),torch.stack(expected));se=error(torch,w["state"],es)
  assert oe["normalized_rms"]<1e-6 and se["normalized_rms"]<1e-6,(name,oe,se)
  results[name]=dict(output=oe,state=se)
 checks.append(dict(name="continued_nonzero_state",chunk=C,lengths=lengths,results=results));write(out,record)
w=workload(torch,trace,[0,1,17,65],nonzero=True);w["idx"][1]=-1
results=correctness(torch,w,{"original":call(torch,w,32,"kda_flow",0,32,True),"tuned":call(torch,w,32,"kda_cache",13,32,True)})
checks.append(dict(name="negative_slot_zero_output_empty_segment",results=results));write(out,record)
from balanced_affinity import verify
record.update(complete=True,last_affinity=verify(32,cpus),check_groups=len(checks),arm_checks=sum(len(x["results"]) for x in checks),all_same_chunk_bitwise=all(y["output"]["bitwise"] and y["state"]["bitwise"] for x in checks for y in x["results"].values()))
write(out,record);print("VALIDATION COMPLETE",record["check_groups"],record["arm_checks"],"bitwise",record["all_same_chunk_bitwise"],flush=True)
