"""Extend the frozen Base/FuseRow1 numerical check to 64 updates. Docker only."""
from pathlib import Path
import sys,json,hashlib
assert Path("/.dockerenv").exists()
ROOT=Path("/workspace");HERE=Path(__file__).resolve().parent;DEST=ROOT/"reports/kda_system/decode_paper_20261203"
sys.path.insert(0,str(ROOT/"research/kda_system/decode_custom_20261202"))
import common as c
torch=c.torch
records=[]
for seed in (31,32,33):
 for B in (1,2,4,8,16):
  for safe in (False,True):
   for dtype in (torch.float32,torch.bfloat16):
    f=c.fixture(B,seed,csdtype=dtype,optional=not safe);f["lower"]=-5. if safe else float("nan")
    if B>1:f["idx"][-1]=-1
    snapshots={}
    for name in ("Base","FuseRow1"):
     c.reset(f)
     for step in range(64):c.run(f,name)
     snapshots[name]=(f["out"].clone(),f["state"].clone(),f["cs"].clone())
    a=snapshots["Base"];b=snapshots["FuseRow1"]
    r={"seed":seed,"B":B,"safe":safe,"conv_dtype":str(dtype),"steps":64,
      "output":c.error(b[0],a[0]),"state":c.error(b[1],a[1]),"conv_bitwise":torch.equal(a[2],b[2])}
    assert r["conv_bitwise"] and r["output"]["nrms"]<.002 and r["state"]["nrms"]<2e-6,r
    assert torch.isfinite(b[0]).all() and torch.isfinite(b[1]).all()
    records.append(r)
result={"complete":True,"records":records,"count":len(records),
 "native_receipt":json.loads((ROOT/".cache/torch_extensions/kda_decode_custom_20261202/receipt.json").read_text()),
 "scope":"Base/FuseRow1 horizon extension; original independent FP64/branch validation remains separately archived."}
(DEST/"validation_64step.json").write_text(json.dumps(result,indent=2)+"\n")
print("DECODE_64STEP_VALIDATED",len(records),flush=True)
