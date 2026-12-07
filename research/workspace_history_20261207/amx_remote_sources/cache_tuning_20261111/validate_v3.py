"""Validate physical Delta padding under every chunk and producer mode."""
from common_v3 import *
torch,trace,receipt,cpus=setup_v3(32)
checks=[];record=dict(complete=False,environment=receipt,checks=checks);out=O/"VALIDATION_V3.json";assert not out.exists();write(out,record)
tails=[0,1,16,17,31,32,33,63,64,65,127,128,129]
for C in [16,32,64,128]:
 w=workload(torch,trace,tails,seed=45,nonzero=True)
 calls={"original":call(torch,w,32,"kda_flow",0,C)}
 for v in [0,1,2,3,13,33,34,35,45,46,47]:calls[f"v3_{v}"]=call(torch,w,32,"kda_cache_v3",v,C)
 result=correctness(torch,w,calls)
 for name,x in result.items():assert x["output"]["bitwise"] and x["state"]["bitwise"],(C,name,x)
 checks.append(dict(name="all_tails",chunk=C,results=result));write(out,record);print("V3 TAILS",C,flush=True)
w=workload(torch,trace,[1,65,129],nonzero=True)
for tune in [0,1,2,4,7,8,15,16,31]:
 op0=torch.ops.kda_flow.balanced;op1=torch.ops.kda_cache_v3.balanced
 reset(w);expected=op0(*w["tensors"],w["state"],w["idx"],w["cu"],64,7,tune)[0].clone();es=w["state"].clone()
 reset(w);got=op1(*w["tensors"],w["state"],w["idx"],w["cu"],64,7,tune+32*33)[0]
 oe=error(torch,got,expected);se=error(torch,w["state"],es);assert oe["bitwise"] and se["bitwise"],(tune,oe,se)
 checks.append(dict(name="producer_flags",tune=tune,results={"v33":dict(output=oe,state=se)}));write(out,record)
w=workload(torch,trace,[65],heads=96,strided=True,nonzero=True)
calls={"original":call(torch,w,32,"kda_flow",0,128),"v34":call(torch,w,32,"kda_cache_v3",34,128),"observer":call(torch,w,32,"kda_cache_v3_profile",34,128)}
reset(w);expected=torch.stack([calls["original"](i)[0].clone() for i in range(3)]);es=w["state"].clone();result={}
for name,op in calls.items():
 reset(w);got=torch.stack([op(i)[0].clone() for i in range(3)]);oe=error(torch,got,expected);se=error(torch,w["state"],es)
 assert oe["bitwise"] and se["bitwise"],(name,oe,se);result[name]=dict(output=oe,state=se)
checks.append(dict(name="continued_H96_synthetic_strided",head_provenance="Repeated A3B heads for synthetic sensitivity, not trained K3",results=result))
record.update(complete=True,all_bitwise=True,arm_checks=sum(len(x["results"]) for x in checks));write(out,record);print("V3 VALIDATION",record["arm_checks"],"bitwise",flush=True)
