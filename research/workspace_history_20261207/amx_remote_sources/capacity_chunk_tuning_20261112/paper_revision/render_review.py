"""Render the capacity pages for manual visual inspection."""
from pathlib import Path
import subprocess,json,hashlib
R=Path("/workspace");O=R/"reports/kda_system/capacity_chunk_tuning_20261112/paper_revision";B=O/"build_v2";V=O/"review_v2"
V.mkdir(parents=True,exist_ok=True);r=json.loads((O/"CANDIDATE_BUILD_V2.json").read_text());assert r["compiled"]
files=[]
for p in r["review_pages"]:
    prefix=V/f"page{p}"
    subprocess.run(["pdftoppm","-f",str(p),"-l",str(p),"-singlefile","-r","140","-png",str(B/"main.pdf"),str(prefix)],check=True)
    files.append(prefix.with_suffix(".png"))
(O/"RENDER_RECEIPT_V2.json").write_text(json.dumps({"complete":True,"pages":r["review_pages"],"pdf_sha256":r["pdf_sha256"],
    "files":{str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}},indent=2)+"\n")
print("RENDERED",r["review_pages"],flush=True)
