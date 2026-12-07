"""Untimed checks for capacity-derived chunks before any latency measurement."""
from capacity_common import *
torch,trace,env,cpus=setup(32)
from balanced_affinity import verify
torch.manual_seed(2026111223)
P=O/"validate_v2";plan=json.loads((P/"plan.json").read_text())
for f,h in plan["hashes"].items():assert sha(R/f)==h,f
out=P/"VALIDATION.json";assert not out.exists()
active={"pid":os.getpid(),"start_tick":Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")",1)[1].split()[19],
        "worker_rel":str(Path(__file__).relative_to(R)),"plan_sha256":sha(P/"plan.json"),"complete":False}
write(P/"active_worker.json",active)
checks=[];failures=[]
record={"complete":False,"environment":env,"plan_sha256":sha(P/"plan.json"),"checks":checks,"failures":failures,
        "tolerance_normalized_rms":.02,"scope":"Untimed validation. Independent FP64 token recurrence; trained BF16 operands; forced prefill; aliased state and unused slots preserved."}
write(out,record)
def save(c):
    checks.append(c);write(out,record)
    print("VALIDATE",len(checks),c["kind"],c.get("chunk",c.get("case","")),c.get("pass",True),flush=True)
def check_numeric(w,p,eo,es,kind):
    reset(w);actual,ret=call(torch,w,p)(0)
    oe,se=error(torch,actual,eo),error(torch,w["state"],es)
    slots=set(x for x in w["idx"].tolist() if x>=0)
    unused=[i for i in range(w["initial"].shape[0]) if i not in slots]
    alias=ret.data_ptr()==w["state"].data_ptr()
    untouched=torch.equal(w["state"][unused],w["initial"][unused])
    ok=oe["finite"] and se["finite"] and max(oe["normalized_rms"],se["normalized_rms"])<.02 and alias and untouched
    c={"kind":kind,"chunk":p["chunk"],"parameters":p,"lengths":w["lengths"],"heads":w["H"],
       "output":oe,"state":se,"aliased":alias,"unused_untouched":untouched,"pass":ok}
    if not ok:failures.append(c)
    save(c)
    return ok
# The new binary differs from the frozen selected reference only in its guard.
for C in [32,64,128]:
    for lengths in [[0],[1],[17],[65],[129],[0,17,65]]:
        w=workload(torch,trace,lengths,heads=2,nonzero=True,strided=True,invalid=len(lengths)>1)
        p=dict(ANCHOR,chunk=C)
        reset(w);old=previous.call(torch,w,"gpu_tuned",p)(0)[0].clone();st=w["state"].clone()
        reset(w);new=call(torch,w,p)(0)[0]
        ok=torch.equal(old,new) and torch.equal(st,w["state"])
        c={"kind":"source_copy_bitwise","chunk":C,"lengths":lengths,"pass":ok}
        if not ok:failures.append(c)
        save(c)
# Every distinct derived C checked independently; use a real tail/nonzero state.
design=json.loads((O/"DESIGN_PLAN.json").read_text())
chunks=sorted({v["parameters"]["chunk"] for case in design["cases"] for v in case["variants"]})
small_w=workload(torch,trace,[0,17,129],heads=2,nonzero=True,strided=True,invalid=True)
torch.set_num_threads(1);eo,es=oracle(torch,small_w);torch.set_num_threads(32)
for C in [c for c in chunks if c<=1296]:
    check_numeric(small_w,dict(ANCHOR,chunk=C),eo,es,"derived_C_FP64_tail")
    reset(small_w);plain=call(torch,small_w,dict(ANCHOR,chunk=C))(0)[0].clone();ps=small_w["state"].clone()
    reset(small_w);observed,ret,stats=call(torch,small_w,dict(ANCHOR,chunk=C),profile=True)(0)
    ok=torch.equal(plain,observed) and torch.equal(ps,small_w["state"]) and stats.numel()==16 and bool((stats>=0).all())
    c={"kind":"observer_bitwise","chunk":C,"stats_count":stats.numel(),"pass":ok}
    if not ok:failures.append(c)
    save(c)
# Long C values are checked with actual long inputs rather than only padded zeros.
for C in [c for c in chunks if c>1296]:
    w=workload(torch,trace,[6843],heads=1,nonzero=True,strided=True)
    torch.set_num_threads(1);eo_long,es_long=oracle(torch,w);torch.set_num_threads(32)
    check_numeric(w,dict(ANCHOR,chunk=C),eo_long,es_long,"derived_C_FP64_long")
    reset(w);plain=call(torch,w,dict(ANCHOR,chunk=C))(0)[0].clone();ps=w["state"].clone()
    reset(w);observed,ret,stats=call(torch,w,dict(ANCHOR,chunk=C),profile=True)(0)
    ok=torch.equal(plain,observed) and torch.equal(ps,w["state"]) and stats.numel()==16 and bool((stats>=0).all())
    c={"kind":"observer_bitwise_long","chunk":C,"stats_count":stats.numel(),"pass":ok}
    if not ok:failures.append(c)
    save(c)
# Verify full H32 large-grid and small-grid workloads, including derived state tiles.
for case in design["cases"]:
    if case["cores"]!=64:continue
    w=workload(torch,trace,case["lengths"],heads=case["heads"],nonzero=True)
    reset(w);eo=previous.call(torch,w,"gpu_tuned",ANCHOR)(0)[0].clone();es=w["state"].clone()
    for v in case["variants"]:
        if max(case["lengths"])>4000 and v["parameters"]["chunk"]>1296:continue
        check_numeric(w,v["parameters"],eo,es,"trained_geometry_reference")
    del w
w=workload(torch,trace,[17,65],heads=2,nonzero=True)
for C in [-16,0,8,17,8208]:
    reset(w);rejected=False
    try:call(torch,w,dict(ANCHOR,chunk=C))(0)
    except RuntimeError:rejected=True
    ok=rejected and torch.equal(w["state"],w["initial"])
    c={"kind":"invalid_chunk_prewrite","chunk":C,"pass":ok}
    if not ok:failures.append(c)
    save(c)
record.update(complete=not failures,utc=utc(),count=len(checks),derived_chunks=chunks,
              last_affinity=verify(32,cpus),max_normalized_rms=max(c[s]["normalized_rms"] for c in checks if "output" in c for s in ["output","state"]))
write(out,record);active["complete"]=True;write(P/"active_worker.json",active)
print("CAPACITY VALIDATION COMPLETE",record["complete"],len(checks),"checks","max RMS",record["max_normalized_rms"],flush=True)
assert record["complete"],failures
