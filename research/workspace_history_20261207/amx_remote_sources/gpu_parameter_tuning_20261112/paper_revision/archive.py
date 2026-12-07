"""Archive the current user-facing paper before the parameter-baseline revision."""
from pathlib import Path
import hashlib,json,shutil,datetime
assert Path("/.dockerenv").exists()
R=Path("/workspace");P=R/"paper";O=R/"reports/kda_system/gpu_parameter_tuning_20261112/paper_revision";A=O/"previous_paper"
O.mkdir(parents=True,exist_ok=True)
assert not (O/"PREVIOUS_PAPER_RECEIPT.json").exists()
assert hashlib.sha256((P/"main.pdf").read_bytes()).hexdigest()=="c0a11839c0cf4adfe0f3ea3e95b85e279770ee41ade1027336b57f8b940b2bf4"
assert (P/"main.tex").read_bytes()==(P/"main.source.tex").read_bytes()
files=[f for f in P.iterdir() if f.is_file() and f.suffix in [".tex",".bib",".bbl",".pdf"]]
files += [f for f in (P/"generated").iterdir() if f.is_file() and f.suffix in [".tex",".pdf",".svg",".png"]]
hashes={}
for f in files:
    rel=f.relative_to(P);dest=A/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    hashes[str(rel)]=hashlib.sha256(dest.read_bytes()).hexdigest()
receipt={"complete":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"archive":str(A.relative_to(R)),"hashes":hashes}
(O/"PREVIOUS_PAPER_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("PAPER ARCHIVED",len(files),"files",hashes["main.pdf"],flush=True)
