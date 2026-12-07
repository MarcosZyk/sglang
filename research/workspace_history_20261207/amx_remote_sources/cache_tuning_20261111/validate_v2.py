"""Validate live-range constrained coefficients and output-policy diagnostics."""
from common_v2 import *
torch,trace,receipt,cpus=setup_v2(32)
checks=[];record=dict(complete=False,environment=receipt,checks=checks);out=O/"VALIDATION_V2.json";assert not out.exists()
write(out,record)
tails=[0,1,16,17,31,32,33,63,64,65,127,128,129]
for C in [16,32,64,128]:
 w=workload(torch,trace,tails,seed=29,nonzero=True)
 arms=[dict(name="original",module="kda_flow",variant=0,chunk=C)]+[dict(name=f"v2_{v}",module="kda_cache_v2",variant=v,chunk=C) for v in [0,13,16,17,20,24,29,30,31]]
 calls={x["name"]:call_arm(torch,w,32,x) for x in arms};result=correctness(torch,w,calls)
 for name,x in result.items():assert x["output"]["bitwise"] and x["state"]["bitwise"],(C,name,x)
 checks.append(dict(chunk=C,name="all_tails",results=result));write(out,record)
w=workload(torch,trace,[65],nonzero=True);arms=[dict(name=f"{m}_mode{o}",module=m,variant=29 if m=="kda_cache_v2" else 0,chunk=32,output_mode=o) for m in ["kda_flow","kda_cache_v2"] for o in [0,1,2]]
calls={x["name"]:call_arm(torch,w,32,x) for x in arms};result=correctness(torch,w,calls)
for name,x in result.items():assert x["output"]["bitwise"] and x["state"]["bitwise"],(name,x)
checks.append(dict(name="full_coverage_output_policies",results=result))
w["idx"][0]=-1;result=correctness(torch,w,calls)
for name,x in result.items():assert x["output"]["bitwise"] and x["state"]["bitwise"],(name,x)
checks.append(dict(name="negative_slot_output_policies",results=result))
w=workload(torch,trace,[129],heads=96,strided=True,nonzero=True)
calls={"original":call(torch,w,32,"kda_flow",0,64),"v29":call(torch,w,32,"kda_cache_v2",29,64),"observer":call(torch,w,32,"kda_cache_v2_profile",29,64)}
reset(w);expected=torch.stack([calls["original"](i)[0].clone() for i in range(3)]);es=w["state"].clone();result={}
for name,op in calls.items():
 reset(w);got=torch.stack([op(i)[0].clone() for i in range(3)]);oe=error(torch,got,expected);se=error(torch,w["state"],es)
 assert oe["bitwise"] and se["bitwise"],(name,oe,se);result[name]=dict(output=oe,state=se)
checks.append(dict(name="continued_H96_synthetic_strided",head_provenance="Repeated A3B heads for synthetic sensitivity, not trained K3",results=result))
record.update(complete=True,all_bitwise=True,arm_checks=sum(len(x["results"]) for x in checks));write(out,record);print("V2 VALIDATION",record["arm_checks"],"bitwise",flush=True)
