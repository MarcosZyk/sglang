"""Numerical and domain-pairing validation for cooperative C32 prefill."""
from pathlib import Path
import datetime
import hashlib
import json
import sys

assert Path("/.dockerenv").exists()
ROOT=Path("/workspace")
HERE=Path(__file__).resolve().parent
OUT=ROOT/"reports/kda_system/cooperative_head_20261130"
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/"research/kda_system"))
from balanced_affinity import configure,verify
cpus=configure(64)
import torch
torch.set_grad_enabled(False)
torch.set_num_threads(64)
torch.set_num_interop_threads(1)
binary=ROOT/".cache/torch_extensions/kda_cache_team_20261130/kda_cache_team_experiment.so"
torch.ops.load_library(str(binary))
raw=torch.load(ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt",weights_only=True)
base={name:raw[name].contiguous() for name in ("q","k","v")}
base["g"]=raw["g"].float().contiguous()
base["beta"]=raw["beta"].float().contiguous()
assert base["q"].shape==(4096,32,128)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
cases=[
 ("L1",[1]),("L16",[16]),("L17",[17]),("L32",[32]),("L33",[33]),
 ("L64",[64]),("L127",[127]),("L256",[256]),("L4096",[4096]),
 ("L6843",[6843]),("L8192",[8192]),("B2_equal",[127,127]),
 ("B2_ragged",[33,64]),("B4_ragged",[0,17,65,0]),
 ("B4_invalid",[33,0,64,17]),
]
configs=[
 ("team_shared_pv1_w1",1,1,0,0),
 ("team_repl_pv2_w1",2,1,0,1),
 ("team_shared_pv2_w1",2,1,0,0),
 ("team_shared_pv2_w2",2,2,0,0),
 ("team_shared_pv2_w4",2,4,0,0),
 ("team_shared_pv2_w8",2,8,0,0),
 ("team_shared_pv4_w4",4,4,0,0),
 ("global_shared_pv2_w4",2,4,1,0),
 ("global_shared_pv2_w8",2,8,1,0),
]
records=[]
for case,lengths in cases:
    if case=="B4_invalid":indices=[0,-1,2,3]
    else:indices=list(range(len(lengths)))
    values={}
    for key,src in base.items():
        pieces=[]
        for i,L in enumerate(lengths):
            if L:
                repeat=(L+4095)//4096
                pieces.append(src.repeat((repeat,1,1) if key!="beta" else (repeat,1))[:L])
        values[key]=torch.cat(pieces,dim=0) if pieces else src[:0]
    cu=[0]
    for L in lengths:cu.append(cu[-1]+L)
    idx=torch.tensor(indices,dtype=torch.int32)
    cu=torch.tensor(cu,dtype=torch.int32)
    shape=(len(lengths),32,128,128)
    for init in ("zero","continued"):
        torch.manual_seed(1207)
        initial=torch.zeros(shape,dtype=torch.float32) if init=="zero" else torch.randn(shape,dtype=torch.float32).mul_(0.01)
        state=initial.clone()
        ref=torch.ops.kda_cache_vecnorm.reference(
            values["q"],values["k"],values["v"],values["g"],values["beta"],
            state,idx,cu,32,8,447)[0].clone()
        ref_state=state.clone()
        for name,pv,window,scope,prep_mode in configs:
            state.copy_(initial)
            out=torch.ops.kda_cache_team.prefill(
                values["q"],values["k"],values["v"],values["g"],values["beta"],
                state,idx,cu,32,pv,window,scope,prep_mode,0,True)[0]
            output_abs=float((out.float()-ref.float()).abs().max()) if out.numel() else 0.
            state_abs=float((state-ref_state).abs().max())
            row=dict(case=case,lengths=lengths,initial=init,arm=name,
                     output_bitwise=bool(torch.equal(out,ref)),
                     state_bitwise=bool(torch.equal(state,ref_state)),
                     output_max_abs=output_abs,state_max_abs=state_abs,
                     output_finite=bool(torch.isfinite(out).all()),
                     state_finite=bool(torch.isfinite(state).all()))
            records.append(row)
            if not (row["output_finite"] and row["state_finite"] and
                    output_abs<=1e-5 and state_abs<=1e-5):
                print("VALIDATION_FAILURE",row,flush=True)
                raise AssertionError(row)
        print("VALIDATED",case,init,flush=True)
# Profile one representative run to record actual physical-core pairing.
values={key:src for key,src in base.items()}
idx=torch.tensor([0],dtype=torch.int32)
cu=torch.tensor([0,4096],dtype=torch.int32)
state=torch.zeros((1,32,128,128),dtype=torch.float32)
_,_,mapping=torch.ops.kda_cache_team.profile_prefill(
    values["q"],values["k"],values["v"],values["g"],values["beta"],
    state,idx,cu,32,2,2,0,0,0,True)
mapping=mapping.tolist()
pairs={}
for tid,row in enumerate(mapping):
    team,rank=int(row[2]),int(row[3])
    if team>=0:pairs.setdefault(team,[]).append(dict(
        tid=tid,cpu=int(row[0]),domain=int(row[1]),rank=rank,
        prep_ms=row[4],consume_ms=row[5],wait_ms=row[6],
        loop_ms=row[7],affinity_count=int(row[8])))
assert len(pairs)==32 and all(len(p)==2 and {v["rank"] for v in p}=={0,1} for p in pairs.values())
same_domain=sum(len({v["domain"] for v in p})==1 for p in pairs.values())
assert all(v["affinity_count"]==1 for p in pairs.values() for v in p)
result=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            source_sha256=sha(HERE/"cooperative_head.inc"),binary_sha256=sha(binary),
            trace_sha256=sha(ROOT/"reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt"),
            affinity=verify(64,cpus),records=records,domain_pairs=pairs,
            same_domain_teams=same_domain,total_teams=len(pairs))
dest=OUT/"validation.json"
dest.write_text(json.dumps(result,indent=2)+"\n")
print("VALIDATION_COMPLETE",len(records),"bitwise",
      sum(x["output_bitwise"] and x["state_bitwise"] for x in records),
      "same_domain",same_domain,"/",len(pairs),dest,flush=True)
