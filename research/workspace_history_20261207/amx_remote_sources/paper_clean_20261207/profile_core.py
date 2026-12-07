"""8K unchunked V7 core decomposition from the same serving capture."""
from pathlib import Path
import argparse,ctypes,hashlib,json,os,random,statistics,sys,time
assert Path("/.dockerenv").exists()
p=argparse.ArgumentParser();p.add_argument("--capture",required=True);p.add_argument("--load",type=int,required=True);p.add_argument("--output",required=True);p.add_argument("--validate-only",action="store_true");a=p.parse_args()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
domains=[range(8,40),range(48,80),range(88,120)];cpus=[domains[i%3][i//3] for i in range(64)]
os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS="64",OMP_THREAD_LIMIT="64",OMP_PROC_BIND="true",
 OMP_PLACES=",".join("{"+str(x)+"}" for x in cpus),OMP_WAIT_POLICY="ACTIVE",MKL_NUM_THREADS="64")
ctypes.CDLL("libnuma.so.1")
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
os.sched_setaffinity(0,cpus);torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
helper=ctypes.CDLL(str(ROOT/".cache/torch_extensions/kda_paper_clean_20261207/affinity.so"))
assert helper.bind_ordered((ctypes.c_int*64)(*cpus),64)==0
os.environ["AMX_KDA_AB_CONTROL"]="/tmp/profile_core_unused"
sys.path.insert(0,str(ROOT/"research/kda_system/gpu_graph_ab_v2_20261201"))
import runtime_ab;runtime_ab.load()
for rel in ("kda_paper_clean_20261207/kda_paper_gpu_v7_audit.so",
 "kda_paper_clean_20261207/kda_paper_clean_20261207.so",
 "kda_gpu_port_v7_detail_20261130/kda_gpu_port_v7_detail.so"):
 torch.ops.load_library(str(ROOT/".cache/torch_extensions"/rel))
vals=list(torch.load(a.capture,weights_only=False)["args"])
if len(vals)==18:vals += [0,False]
T=vals[0].size(0);H=32;D=128
assert T==8192 and vals[13].numel()==2 and int(vals[14][0])==0 and not vals[17]
slot=int(vals[12][0])
vals[10]=vals[10].transpose(1,2)[slot:slot+1].clone().transpose(1,2)
vals[11]=vals[11][slot:slot+1].clone();vals[12]=torch.zeros(1,dtype=torch.int32)
initial_cs=vals[10].clone();initial_state=vals[11].clone()
packed=vals[4].transpose(0,1).contiguous()
bias=vals[5].float().contiguous() if vals[5] is not None else torch.empty(0,dtype=torch.float32)
qkv=torch.ops.kda_short_conv_fused_v2.prefill(vals[0].transpose(0,1),packed,bias,vals[10],vals[14].gt(0),vals[12],vals[13],T//64).transpose(0,1)
q,k,v=[qkv[:,i*H*D:(i+1)*H*D].view(T,H,D) for i in range(3)]
prefix=vals[1].float().reshape(T,H,D)
factor=vals[6].float().reshape(1,H,1).exp()
prefix.add_(vals[7].float().reshape(1,H,D))
safe=not __import__("math").isnan(vals[15])
if safe:prefix.mul_(factor).sigmoid_().mul_(vals[15])
else:prefix.copy_(torch.nn.functional.softplus(prefix,1,20)).mul_(-factor)
beta=vals[2].float().reshape(T,H).sigmoid()
chunk=prefix.view(T//64,64,H,D)
for i in range(1,64):chunk[:,i].add_(chunk[:,i-1])
state=initial_state.clone()
def call(kind,profile=False):
 ns=torch.ops.kda_gpu_port_v7_detail if kind=="detail" else torch.ops.kda_paper_gpu_v7
 return ns.core_prefill_prefix(q,k,v,prefix,beta,state,vals[12],vals[13],64,True,safe,profile)
def same(x,y):return bool(torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)))
state.copy_(initial_state);base=call("base",False)[0].clone();base_state=state.clone()
validation={}
for kind in ("base","detail"):
 for profile in (False,True):
  state.copy_(initial_state);got=call(kind,profile)[0]
  validation[f"{kind}:{profile}"]={"output_bitwise":same(got,base),"state_bitwise":same(state,base_state)}
  assert all(validation[f"{kind}:{profile}"].values())
# Verify reconstructed conv/gate/prefix feeds exactly the same complete graph.
x=base.float().view(1,T,H,D);mean=(x*x).mean(-1,keepdim=True).add_(vals[16]).rsqrt_();x.mul_(mean)
if vals[8] is not None:x.mul_(vals[8].float())
if vals[9] is not None:x.add_(vals[9].float())
x.mul_(vals[3].float().reshape(1,T,H,D).sigmoid_())
normalized=x.bfloat16().reshape(T,H*D)
vals[10].copy_(initial_cs);vals[11].copy_(initial_state);vals[-2]=0;vals[-1]=False
graph=torch.ops.kda_paper_clean;graph.reserve_forward_workspace(vals[0],T,H)
full,_=graph.forward(*vals)
validation["reconstructed_graph"]={"output_bitwise":same(normalized,full),"state_bitwise":same(base_state,vals[11])}
assert all(validation["reconstructed_graph"].values()),validation["reconstructed_graph"]
if a.validate_only:
 target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists()
 target.write_text(json.dumps({"complete":True,"validation_only":True,"validation":validation,
  "capture_sha256":hashlib.sha256(Path(a.capture).read_bytes()).hexdigest(),"safe_gate":safe},indent=2)+"\n")
 print("V7_DETAIL_VALIDATION_ONLY_PASS",validation,flush=True);raise SystemExit(0)
for kind in ("base","detail"):
 for _ in range(3):state.copy_(initial_state);call(kind,True)
result={"complete":False,"load":a.load,"T":T,"B":1,"C":64,"cores":64,"wait_policy":"ACTIVE",
 "capture_sha256":hashlib.sha256(Path(a.capture).read_bytes()).hexdigest(),"validation":validation,
 "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"fine_source_sha256":hashlib.sha256((ROOT/"research/kda_system/gpu_cost_detail_20261130/kda_gpu_port_v7_detail.cpp").read_bytes()).hexdigest(),
 "fine_binary_sha256":hashlib.sha256((ROOT/".cache/torch_extensions/kda_gpu_port_v7_detail_20261130/kda_gpu_port_v7_detail.so").read_bytes()).hexdigest(),
 "native_receipt":json.loads((HERE/"build_receipt.json").read_text()),"safe_gate":safe,
 "coarse_names":["q_norm","k_norm","borrowed_prefix","diag_coeff","inter_coeff_plus_full_inverse","operand_U_Z_Kend","state_scan","independent_readout"],
 "fine_names":[["inter_coeff","full_inverse"],["operand_prepare","U_gemm_store","Z_gemm_store","Kend"],
 ["snapshot_write","state_pack","prediction_gemm","delta","decay","state_update_gemm"],
 ["q_gate_reconstruction","snapshot_read_pack","incoming_readout_gemm","delta_readout_gemm","output_store"]],
 "pairs":[],"coarse_samples":[]}
out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);assert not out.exists()
def save():out.write_text(json.dumps(result,indent=2)+"\n")
def sample(kind,profile):
 state.copy_(initial_state)
 start=time.perf_counter_ns();r=call(kind,profile);elapsed=(time.perf_counter_ns()-start)/1e6
 row={"kind":kind,"profile":profile,"wall_ms":elapsed}
 if profile:row["coarse_ms"]=[float(v)*1000 for v in r[2].tolist()]
 if kind=="detail" and profile:row["fine_s"]=torch.ops.kda_gpu_port_v7_detail.get_detail().tolist()
 return row
schedule=[(rep,kind) for rep in range(5) for kind in ("base","detail")]
random.Random(61207+a.load).shuffle(schedule)
for rep,candidate in schedule:
 arms=[]
 for kind,profile in (("base",False),(candidate,True),("base",False)):
  samples=[sample(kind,profile) for _ in range(5)]
  arms.append({"kind":kind,"profile":profile,"samples":samples,"median_ms":statistics.median(r["wall_ms"] for r in samples)})
 x,c,y=[v["median_ms"] for v in arms]
 result["pairs"].append({"round":rep,"candidate":candidate,"arms":arms,"overhead_ratio":c/(.5*(x+y)),"aa_pct":100*abs(x-y)/(.5*(x+y))})
 if candidate=="base":result["coarse_samples"].extend(arms[1]["samples"])
 save()
result["complete"]=True;save();print("V7_CORE_DETAIL_COMPLETE",a.load,validation,flush=True)
