"""Preserve the current published manuscript before clarity edits."""
import json,hashlib,shutil
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path("/workspace");P=ROOT/"paper"
R=ROOT/"reports/paper_clarity_20261111";A=R/"previous_paper"
R.mkdir(parents=True,exist_ok=True)
assert not (R/"PREVIOUS_PAPER_RECEIPT.json").exists(),"Archive already exists; do not overwrite."
assert hashlib.sha256((P/"main.pdf").read_bytes()).hexdigest()=="5c97d2741817795c40eba2976f24a2068f939ee733a1ab08472f04a22fb1d555"
files=[p for p in P.iterdir() if p.is_file() and p.suffix in (".tex",".bib",".bbl",".pdf")]
files += [p for p in (P/"generated").iterdir() if p.is_file() and p.suffix in (".tex",".pdf",".svg")]
hashes={}
for p in files:
    rel=p.relative_to(P);dest=A/rel;dest.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(p,dest)
    hashes[str(rel)]=hashlib.sha256(dest.read_bytes()).hexdigest()
receipt={"utc":datetime.now(timezone.utc).isoformat(),"archive":str(A.relative_to(ROOT)),
         "hashes":hashes,"published_pdf_bytes":(P/"main.pdf").stat().st_size}
(R/"PREVIOUS_PAPER_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
print(json.dumps({"archived":len(files),"archive":str(A),"main_pdf_sha256":hashes["main.pdf"]},indent=2))
