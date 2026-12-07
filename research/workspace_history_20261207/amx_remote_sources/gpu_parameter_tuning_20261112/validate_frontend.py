"""Real SGLang calls for the selected parameter-only port, untimed."""
from padded_common import *
import importlib.metadata
torch,trace,env,cpus=setup(32)
import sglang_adapter_tuned as adapter
from sglang.srt.layers.attention.linear.kernels import kda_triton
original_extend=kda_triton.TritonKDAKernel.extend
kernel=adapter.install();assert kernel.extend.__func__ is original_extend
p=json.loads((O/"SELECTED_PARAMETERS.json").read_text())["parameters"]
checks=[]
torch.manual_seed(20261112)
for phase,lengths in [("prefill",[17,65]),("prefill",[1]),("decode",[1,1])]:
    T=sum(lengths);H=2;B=len(lengths)
    q=torch.randn(1,T,H,128,dtype=torch.bfloat16);k=torch.randn_like(q);v=torch.randn_like(q)*.1
    raw=torch.randn_like(q);beta=torch.randn(1,T,H,dtype=torch.bfloat16)
    A_log=torch.randn(H)*.01;bias=torch.randn(H*128)*.1
    idx=torch.arange(B,dtype=torch.int32);cu=torch.tensor([0]+torch.tensor(lengths).cumsum(0).tolist(),dtype=torch.int32)
    for bound in [None,-5.]:
        initial=torch.randn(B+2,H,128,128)*.01;state=initial.clone();control=initial.clone()
        gate,b=adapter.shared.prepare(raw,beta,T,H,A_log=A_log,dt_bias=bias,lower_bound=bound,beta_is_raw=True)
        expected,_=torch.ops.kda_gpu_tuned_pad.core(q[0],k[0],v[0],gate,b,control,idx,cu,p["chunk"],True,phase=="prefill",p["state_tile"],p["output_tile"],p["dot_n"],p["inverse_padding"])
        if phase=="prefill":
            got,intermediate=kernel.extend(q,k,v,raw,beta,ssm_states=state,cache_indices=idx,query_start_loc=cu,A_log=A_log,dt_bias=bias,lower_bound=bound,beta_is_raw=True)
            assert intermediate is None
        else:
            got=kernel.decode(q,k,v,raw,beta,A_log=A_log,dt_bias=bias,ssm_states=state,cache_indices=idx,query_start_loc=cu,lower_bound=bound)
        assert torch.equal(got[0],expected) and torch.equal(state,control)
        checks.append({"kind":"real_SGLang_"+phase,"lengths":lengths,"bound":bound,"bitwise_with_selected_core":True})
w=workload(torch,trace,[326,624,1286,2908])
control=w["initial"].clone();expected,_=torch.ops.kda_gpu_tuned_pad.core(*w["x"],control,w["idx"],w["cu"],p["chunk"],True,True,p["state_tile"],p["output_tile"],p["dot_n"],p["inverse_padding"])
got,intermediate=kernel.extend(*[a.unsqueeze(0) for a in w["x"]],ssm_states=w["state"],cache_indices=w["idx"],query_start_loc=w["cu"],beta_is_raw=False)
assert intermediate is None and torch.equal(got[0],expected) and torch.equal(w["state"],control)
checks.append({"kind":"trained_H32_ragged_real_SGLang_extend","lengths":w["lengths"],"bitwise_with_selected_core":True})
reset(w)
try:kernel.extend(*[a.unsqueeze(0) for a in w["x"]],ssm_states=w["state"],cache_indices=w["idx"],query_start_loc=w["cu"],return_intermediate_states=True)
except NotImplementedError:pass
else:raise AssertionError("snapshot option accepted")
assert torch.equal(w["state"],w["initial"])
checks.append({"kind":"real_SGLang_snapshot_rejection_before_mutation"})
from balanced_affinity import verify
record={"complete":True,"utc":utc(),"environment":env,"checks":checks,"check_count":len(checks),
        "parameters":p,"sglang_cpu":importlib.metadata.version("sglang-cpu"),"last_affinity":verify(32,cpus),
        "selected_sha256":sha(O/"SELECTED_PARAMETERS.json"),
        "hashes":{str(f.relative_to(R)):sha(f) for f in [S/"sglang_adapter_tuned.py",Path(__file__),R/"research/kda_system/gpu_naive_port_v5_20261111/sglang_runtime_v2.py"]},
        "scope":"Untimed real SGLang frontend validation, new test process only"}
assert not (O/"SGLANG_FRONTEND_VALIDATION.json").exists()
write(O/"SGLANG_FRONTEND_VALIDATION.json",record);print("TUNED SGLANG FRONTEND PASSED",len(checks),flush=True)
