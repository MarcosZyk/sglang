"""Render changed paper pages for native local-image review."""
from common_breakdown import *
import subprocess
V=O/"paper_revision";B=V/"build";D=V/"review";D.mkdir(exist_ok=True)
rec=json.loads((V/"CANDIDATE_BUILD.json").read_text());assert rec["compiled"]
files=[]
for p in rec["review_pages"]:
    f=D/f"page{p}";subprocess.run(["pdftoppm","-f",str(p),"-l",str(p),"-singlefile","-r","140","-png",str(B/"main.pdf"),str(f)],check=True)
    files.append(f.with_suffix(".png"))
write(V/"RENDER_RECEIPT.json",{"complete":True,"pages":rec["review_pages"],"pdf_sha256":rec["pdf_sha256"],
                               "files":{str(f.relative_to(R)):sha(f) for f in files}})
print("RENDERED",rec["review_pages"],flush=True)
