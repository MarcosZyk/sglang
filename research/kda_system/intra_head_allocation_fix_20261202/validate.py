"""Validate persistent scratch with changing geometries and full graphs. Docker only."""
from pathlib import Path
import json,os,hashlib
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/intra_head_allocation_fix_20261202"
OUT.mkdir(parents=True,exist_ok=True)
import sys
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import cpus_for
cpus=cpus_for(64);os.sched_setaffinity(0,cpus)
os.environ["OMP_NUM_THREADS"]="64";os.environ["MKL_NUM_THREADS"]="64"
for key in ("OMP_PLACES","OMP_PROC_BIND","OMP_WAIT_POLICY"):os.environ.pop(key,None)
import torch,sgl_kernel
torch.set_grad_enabled(False);torch.set_num_threads(64);torch.set_num_interop_threads(1)
torch.ops.sgl_kernel.init_cpu_threads_env(",".join(map(str,cpus)))
for name in ("kda_head_diagnostic_20261201","kda_head_reuse_20261202"):
    torch.ops.load_library(str(ROOT/".cache/torch_extensions"/name/(name+".so")))
old=torch.ops.kda_head_diagnostic;new=torch.ops.kda_head_reuse
configs=[(1,1,0,1),(2,1,0,1),(2,8,0,2),(4,8,0,2),
         (2,1,0,0),(2,8,0,0),(4,8,0,0),(2,8,1,0)]
cases=[([n],[0],2) for n in (1,16,17,31,32,33,127,256,257,511,1025,4096)]
cases += [([33,257],[0,1],4),([0,33,257,65],[0,1,-1,2],4),([0,0],[-1,0],2)]
rows=[];torch.manual_seed(1202001)
for case,(lengths,slots,H) in enumerate(cases):
    T=sum(lengths);D=128;B=len(lengths)
    combined=torch.randn(T,H*D*3).bfloat16()
    q,k,v=(combined.narrow(1,i*H*D,H*D).view(T,H,D) for i in range(3))
    g=-torch.rand(T,H,D)*0.1;beta=torch.rand(T,H)
    idx=torch.tensor(slots,dtype=torch.int32)
    cu=torch.tensor([0]+list(torch.tensor(lengths).cumsum(0).tolist()),dtype=torch.int32)
    initial=torch.randn(max(3,max(slots)+1),H,D,D)*0.01
    for pv,W,scope,mode in configs:
        ref_state=initial.clone();test_state=initial.clone()
        for step in range(2):
            ref,_=old.prefill(q,k,v,g,beta,ref_state,idx,cu,32,pv,W,scope,mode,0,True)
            got,_=new.prefill(q,k,v,g,beta,test_state,idx,cu,32,pv,W,scope,mode,0,True)
            assert torch.equal(ref,got) and torch.equal(ref_state,test_state),(case,pv,W,scope,mode,step)
            rows.append({"case":case,"tokens":T,"heads":H,"lengths":lengths,"slots":slots,
                "pv":pv,"W":W,"scope":scope,"mode":mode,"step":step,"output_bitwise":True,"state_bitwise":True})
    print("REUSE_CORE_CASE",case,T,H,flush=True)
# Every capacity and RV below has been warmed. Alternating modes must not grow.
q,k,v=(torch.randn(257,32,128).bfloat16() for _ in range(3))
g=-torch.rand(257,32,128)*0.1;beta=torch.rand(257,32)
idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,257],dtype=torch.int32)
state=torch.randn(2,32,128,128)*0.01
for config in configs:
    pv,W,scope,mode=config
    new.prefill(q,k,v,g,beta,state,idx,cu,32,pv,W,scope,mode,0,True)
before=new.scratch_growth_count()
for step in range(24):
    pv,W,scope,mode=configs[step%len(configs)]
    new.prefill(q,k,v,g,beta,state,idx,cu,32,pv,W,scope,mode,0,True)
after=new.scratch_growth_count()
assert after==before,(before,after)
growth={"before":before,"after":after,"steady_calls":24,"new_growths":after-before}

for rel in (
 ".cache/torch_extensions/kda_short_conv_20261127/kda_short_conv_20261127.so",
 ".cache/torch_extensions/kda_short_conv_fused_v2_20261128/kda_short_conv_fused_v2_20261128.so",
 ".cache/torch_extensions/kda_gpu_port_v7_20261201/kda_gpu_port_v7.so",
 ".cache/torch_extensions/kda_cache_vecnorm_20261201/kda_cache_vecnorm.so",
 ".cache/torch_extensions/kda_graph_ab_v2_20261201/kda_graph_ab_v2_20261201.so",
 ".cache/torch_extensions/kda_graph_head_reuse_20261202/kda_graph_head_reuse_20261202.so",
 ".cache/torch_extensions/kda_graph_head_reuse_profile_20261202/kda_graph_head_reuse_profile_20261202.so",
): torch.ops.load_library(str(ROOT/rel))
graphs=[]
for tokens,heads,decode,safe in ((16,2,False,False),(33,2,False,False),
    (257,2,False,True),(1024,32,False,False),(8192,32,False,False),(1,32,True,False)):
    torch.manual_seed(1202020+tokens+heads)
    channels=3*heads*128
    mixed=torch.randn(tokens,channels).bfloat16()
    raw_gate=torch.randn(tokens,heads*128).bfloat16()
    raw_beta=torch.randn(tokens,heads).bfloat16()
    norm_gate=torch.randn(tokens,heads*128).bfloat16()
    conv_weight=torch.randn(channels,4)*0.02
    a_log=torch.randn(heads)*0.1;dt_bias=torch.randn(heads*128)*0.1
    norm_weight=(torch.randn(128)*0.05+1).bfloat16();norm_bias=(torch.randn(128)*0.01).bfloat16()
    conv_initial=torch.randn(2,channels,3)*0.05
    state_initial=torch.randn(2,heads,128,128)*0.01
    idx=torch.tensor([0],dtype=torch.int32);cu=torch.tensor([0,tokens],dtype=torch.int32)
    prefix=torch.tensor([0],dtype=torch.int32)
    begin=(mixed,raw_gate,raw_beta,norm_gate,conv_weight,None,a_log,dt_bias,norm_weight,norm_bias)
    end=(idx,cu,prefix,-5.0 if safe else float("nan"),1e-6,decode)
    def run(graph,variant):
        conv=conv_initial.clone();state=state_initial.clone()
        graph.reserve_forward_workspace(mixed,tokens,heads)
        out,times=graph.forward(*begin,conv,state,*end,variant,False)
        assert times is None
        return out,conv,state
    ref=run(torch.ops.kda_graph_ab_v2,1)
    for graph_name in ("kda_graph_head_reuse","kda_graph_head_reuse_profile"):
        graph=getattr(torch.ops,graph_name)
        for variant in (2,3,4,5,6,7,8):
            got=run(graph,variant)
            assert all(torch.equal(a,b) for a,b in zip(got,ref)),(tokens,heads,graph_name,variant)
            if graph_name.endswith("profile"):
                workers=graph.take_worker_metrics(got[0])
                if not decode and tokens>16:
                    assert workers.shape==(64,16)
            graphs.append({"tokens":tokens,"heads":heads,"decode":decode,"safe":safe,
                "graph":graph_name,"variant":variant,"output_bitwise":True,
                "conv_state_bitwise":True,"state_bitwise":True})
    print("REUSE_GRAPH_CASE",tokens,heads,flush=True)
result={"complete":True,"core_comparisons":len(rows),"core_rows":rows,
 "graph_comparisons":len(graphs),"graph_rows":graphs,"growth":growth,
 "runner_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
(OUT/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
print("REUSE_VALIDATION_COMPLETE",len(rows),len(graphs),growth,flush=True)
