"""Check zero padding/source copy and unchanged math under new lda."""
from padded_common import *
torch,trace,env,cpus=setup(32)
checks=[]
for C in [16,32,64,128]:
    for lengths,heads in [([17,65],2),([1286],32)]:
        w=workload(torch,trace,lengths,heads=heads,nonzero=True,strided=True)
        p=dict(DEFAULT,chunk=C,state_tile=64,output_tile=128,dot_n=32)
        reset(w);old=base.call(torch,w,"gpu_tuned",p)(0)[0].clone();old_state=w["state"].clone()
        reset(w);zero=call(torch,w,"gpu_tuned",p)(0)[0].clone();zero_state=w["state"].clone()
        assert torch.equal(old,zero) and torch.equal(old_state,zero_state),(C,lengths,"zero padding")
        checks.append({"kind":"source_copy_zero_padding_bitwise","chunk":C,"lengths":lengths})
        reset(w);p["inverse_padding"]=16;pad=call(torch,w,"gpu_tuned",p)(0)[0]
        oe,se=error(torch,pad,zero),error(torch,w["state"],zero_state)
        assert oe["finite"] and se["finite"] and oe["normalized_rms"]<.02 and se["normalized_rms"]<.02,(C,oe,se)
        checks.append({"kind":"leading_dimension_same_math","chunk":C,"lengths":lengths,"output":oe,"state":se})
# Source-copy defaults remain independent of the parameterization binary.
w=workload(torch,trace,[326],nonzero=True)
checks.append({"kind":"trained_default_source_copy","result":check_calls(torch,w,{"default":call(torch,w,"gpu_default"),"copy":call(torch,w,"gpu_tuned",DEFAULT)})})
from balanced_affinity import verify
record={"complete":True,"utc":utc(),"environment":env,"checks":checks,"count":len(checks),
        "all_padded_bitwise":all(c[s]["bitwise"] for c in checks if c["kind"]=="leading_dimension_same_math" for s in ["output","state"]),
        "last_affinity":verify(32,cpus),"source_FP64_grid_validation":sha(O/"VALIDATION.json")}
assert not (O/"VALIDATION_PADDED.json").exists()
write(O/"VALIDATION_PADDED.json",record);print("PADDING CHECKS PASSED",len(checks),"all padded bitwise",record["all_padded_bitwise"],flush=True)
