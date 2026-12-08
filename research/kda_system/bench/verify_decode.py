"""Independent dense-math decode verification; no model or performance campaign."""
from pathlib import Path
import argparse,ast,hashlib,json,math,subprocess,sys
assert Path("/.dockerenv").exists()
PACKAGE=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PACKAGE))
import torch
from runtime import decode
from decode_cache import ColdDecodeCache,build,span,merged_ranges

def reference(args):
    # Dense tensor equations, independent of native operands(), tile32() and rows().
    x,g,b,ng,cw,cb,al,dt,nw,nb,cs,state,idx,*rest=args
    B=x.size(0);H=32;D=128;C=3*H*D
    slots=idx.long()
    history=cs.index_select(0,slots).float()
    mixed=torch.zeros(B,C,dtype=torch.float32)
    for j in range(3):mixed=mixed+history[:,:,j]*cw[:,j].float()
    mixed=mixed+x.float()*cw[:,3].float()
    if cb is not None:mixed=mixed+cb.float()
    qkv=(mixed*torch.sigmoid(mixed)).to(torch.bfloat16).double().reshape(B,3,H,D)
    q,k,v=qkv.unbind(1)
    q=q/torch.sqrt((q*q).sum(-1,keepdim=True)+1e-6)/math.sqrt(D)
    k=k/torch.sqrt((k*k).sum(-1,keepdim=True)+1e-6)
    factor=al.double().reshape(H).exp()
    gate_input=g.double().reshape(B,H,D)+dt.double().reshape(H,D)
    lower=args[15]
    if math.isnan(lower):log_decay=-factor[None,:,None]*torch.nn.functional.softplus(gate_input,threshold=20)
    else:log_decay=lower*torch.sigmoid(gate_input*factor[None,:,None])
    decay=log_decay.exp()
    beta=b.double().reshape(B,H).sigmoid()
    old=state.index_select(0,slots).double()
    faded=old*decay.unsqueeze(-2)
    prediction=(faded*k.unsqueeze(-2)).sum(-1)
    delta=(v-prediction)*beta.unsqueeze(-1)
    updated=faded+delta.unsqueeze(-1)*k.unsqueeze(-2)
    core=(updated*q.unsqueeze(-2)).sum(-1).to(torch.bfloat16).double()
    normed=core/torch.sqrt((core*core).mean(-1,keepdim=True)+args[16])
    if nw is not None:normed=normed*nw.double()
    if nb is not None:normed=normed+nb.double()
    out=(normed*ng.double().reshape(B,H,D).sigmoid()).to(torch.bfloat16).reshape(B,H*D)
    final_state=state.clone();final_state.index_copy_(0,slots,updated.float())
    final_cs=cs.clone()
    new_history=torch.cat((history[:,:,1:],x.float().unsqueeze(-1)),dim=-1).to(cs.dtype)
    final_cs.index_copy_(0,slots,new_history)
    return out,final_cs,final_state

def synthetic(B,layout=False,lower=float("nan"),optional=False):
    gen=torch.Generator().manual_seed(1024+B)
    rand=lambda *shape:torch.randn(*shape,generator=gen)
    H,D=32,128;C=3*H*D;N=B+2
    storage=rand(B,12576).to(torch.bfloat16)
    x=storage[:,:C];b=storage[:,C:C+H]
    g=(rand(B,H,D)*2).to(torch.bfloat16);ng=rand(B,H,D).to(torch.bfloat16)
    # Exercise the softplus threshold and very small/large gates.
    g.reshape(-1)[:6]=torch.tensor([-40,-20,0,19,20,40],dtype=torch.bfloat16)
    cw=rand(C,4)*0.125;al=rand(H)*0.25-2;dt=rand(H*D)*0.1
    cs=rand(N,C,3)*0.25
    if layout:cs=cs.transpose(1,2).contiguous().transpose(1,2)
    state=rand(N,H,D,D)*0.05
    slots=torch.arange(1,B+1,dtype=torch.int64).flip(0)
    nw=rand(D)*0.1+1
    cb=rand(C)*0.1 if optional else None;nb=rand(D)*0.1 if optional else None
    return [x,g,b,ng,cw,cb,al,dt,nw,nb,cs,state,slots,torch.arange(B+1),slots,
        lower,1e-5,True,3,False]

def fresh(args):
    values=list(args)
    for i in (10,11):values[i]=values[i].clone(memory_format=torch.preserve_format)
    return values

def observed(args,name,cold):
    values=fresh(args)
    decode.BEFORE_KERNEL=cold
    decode.OP.reset_cpp_clocks(False)
    out,_=decode.forward(values,name,False)
    return out.clone(),values[10],values[11]

def main(out):
    for root in ("runtime","bench"):
        for p in (PACKAGE/root).rglob("*.py"):ast.parse(p.read_text(),filename=str(p))
    subprocess.run(["bash","-n",str(PACKAGE/"bench/run_isolated.sh")],check=True)
    build();cold=ColdDecodeCache()
    torch.set_num_interop_threads(1);torch.set_num_threads(1)
    cases=[("real_B1",torch.load(PACKAGE/"inputs/fixtures/decode.pt",weights_only=False)["args"])]
    cases.extend((f"synthetic_B{B}",synthetic(B,layout=B==8,optional=B==4)) for B in (1,2,4,8,16))
    cases.append(("bounded_gate_B2",synthetic(2,lower=-5,optional=True)))
    checks=[]
    for label,values in cases:
        torch.set_num_threads(1);expected=reference(values)
        budgets=(32,48,64,80) if label=="synthetic_B8" else (64,)
        for P in budgets:
            torch.set_num_threads(P)
            observations={}
            for name in ("Base","FuseRow1"):
                warm=observed(values,name,None)
                before=dict(decode.COUNTERS)
                candidate=observed(values,name,cold)
                assert before==decode.COUNTERS
                assert all(torch.equal(a,b) for a,b in zip(warm,candidate)),"Cold preparation changed math"
                torch.testing.assert_close(candidate[2],expected[2],rtol=2e-5,atol=2e-5)
                torch.testing.assert_close(candidate[0].float(),expected[0].float(),rtol=1/128,atol=1e-3)
                assert torch.equal(candidate[1],expected[1]),"conv shift/update"
                observations[name]=candidate
                checks.append({"case":label,"batch":values[0].size(0),"workers":P,"variant":name,
                    "conv_state_bitwise":True,"cold_warm_bitwise":True,"workspace_growth_zero":True,
                    "state_max_abs":(candidate[2]-expected[2]).abs().max().item(),
                    "output_max_abs":(candidate[0].float()-expected[0].float()).abs().max().item(),
                    "cold_event":dict(cold.last)})
            assert all(torch.equal(a,b) for a,b in zip(observations["Base"],observations["FuseRow1"])),"Base/native parity"
    # Complete C++ clock remains inside the data eviction hook, not around it.
    values=fresh(cases[1][1]);decode.BEFORE_KERNEL=cold
    decode.OP.reset_cpp_clocks(True);decode.forward(values,"Base",False)
    _,count=decode.OP.read_cpp_clock(0);assert count==1
    decode.OP.reset_cpp_clocks(False)
    # Unaligned and strided tensor views must include both boundary cache lines.
    storage=torch.zeros(80,dtype=torch.float32)
    view=storage[1:65];begin,end=span(view)
    assert begin<=view.data_ptr() and end>=view.data_ptr()+view.numel()*view.element_size()
    assert begin%64==end%64==0 and end-begin==320
    assert len(merged_ranges([view,view[1:]]))==1
    negative=list(cases[1][1]);negative[12]=torch.tensor([-1])
    try:observed(negative,"Base",cold)
    except AssertionError:pass
    else:raise AssertionError("Cold protocol accepted an inactive slot")
    result={"complete":True,"model_loads":0,"performance_samples":0,
        "reference":"Independent dense Torch equations; FP64 recurrence/norm, original FP32 conv and BF16 boundaries",
        "tolerance":{"state_rtol":2e-5,"state_atol":2e-5,"output_rtol":1/128,"output_atol":1e-3},
        "checks":checks,"base_native_all_bitwise":True,"cpp_clock_one_call":True,
        "unaligned_range_coverage":True,"inactive_slots_rejected":True,
        "cache_control":cold.manifest,
        "production_source_sha256":hashlib.sha256((PACKAGE/"native/decode.cpp").read_bytes()).hexdigest(),
        "production_binary_sha256":hashlib.sha256((PACKAGE/"build/native/kda_decode_custom_20261202/kda_decode_custom_20261202.so").read_bytes()).hexdigest(),
        "verification_source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2)+"\n")
    print("DECODE_INDEPENDENT_MATH_AND_COLD_VERIFIED",len(checks),"checks; no model loads or performance samples",flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);main(p.parse_args().out)
