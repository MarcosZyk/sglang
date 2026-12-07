"""Paired cold-cache complete decode operator measurements. Docker only."""
from common import *
import argparse,time,random,statistics
p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--rounds",type=int,default=9);args=p.parse_args()
os.environ.setdefault("AMX_KDA_AB_CONTROL","/tmp/decode_control_unused")
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"))
import runtime_ab
runtime_ab.load()
flush=torch.zeros(1152*1024*1024,dtype=torch.uint8)
dest=ROOT/"reports/kda_system/decode_custom_20261202";dest.mkdir(parents=True,exist_ok=True)
result={"seed":args.seed,"rounds":args.rounds,"affinity":affinity,"complete":False,"rows":[],
 "flush_bytes":flush.numel(),"L3_bytes":504*1024*1024,"cold":"1152MiB traversal plus clflushopt on each storage",
 "receipt":json.loads((ROOT/".cache/torch_extensions/kda_decode_custom_20261202/receipt.json").read_text())}
result["wait_policy"]=os.environ["OMP_WAIT_POLICY"]
path=dest/(f"cold_{args.seed}.json" if result["wait_policy"]=="PASSIVE" else f"cold_active_{args.seed}.json")
def save():path.write_text(json.dumps(result,indent=2)+"\n")
rng=random.Random(args.seed)
for B in (1,2,4,8,16):
 f=fixture(B,args.seed)
 # Use contiguous storage for the explicit line-eviction audit.
 for k in ("x","g","b","ng"):f[k]=f[k].contiguous()
 cu=torch.arange(B+1,dtype=torch.int32);prefix=torch.zeros(B,dtype=torch.int32)
 def invoke(name):
  if name=="Legacy":
   return torch.ops.kda_graph_ab_v2.forward(f["x"],f["g"],f["b"],f["ng"],f["cw"],f["cb"],f["al"],f["dt"],f["nw"],f["nb"],
    f["cs"],f["state"],f["idx"],cu,prefix,f["lower"],f["eps"],True,1,False)
  return run(f,name)
 def one(name):
  reset(f)
  cold=[f["state"],f["cs"].transpose(1,2),f["x"],f["g"],f["b"],f["ng"]]+list(f["packed"])
  op.cold(flush,cold)
  t=time.perf_counter_ns();invoke(name);return (time.perf_counter_ns()-t)/1e6
 contrasts=[("Legacy","Base"),("Base","Row1"),("Row1","Alg1"),("Row1","Row2"),
  ("Alg1","Alg2"),("Base","Alg2"),("Alg2","FuseAlg2"),("Base","FuseAlg2"),("Base","FuseRow1")]
 if B==1:contrasts.append(("FuseAlg2","Team64"))
 for name in ("Legacy",)+tuple(CONFIGS):
  if name=="Team64" and B!=1:continue
  reset(f);invoke(name)
 for rep in range(args.rounds):
  rng.shuffle(contrasts)
  for base,candidate in contrasts:
   a=one(base);c=one(candidate);b=one(base)
   row={"B":B,"round":rep,"baseline":base,"candidate":candidate,"base0_ms":a,"candidate_ms":c,"base1_ms":b,
    "speedup":((a+b)/2)/c,"aa":abs(a-b)/((a+b)/2),"state_min_logical_bytes":2*B*32*128*128*4}
   result["rows"].append(row)
  save();print("COLD_PROGRESS",args.seed,B,rep,flush=True)
 # Stage profile is separate from speedup samples.
 result.setdefault("profiles",[]).append({"B":B,"Base_stages_ms":run(f,"Base",True)[1].tolist()})
result["complete"]=True;save();print("COLD_COMPLETE",args.seed,len(result["rows"]),flush=True)
