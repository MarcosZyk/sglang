"""Render all main-body pages and selected appendix evidence."""
from common import *
import subprocess
B=O/"build";D=O/"review";D.mkdir(exist_ok=True)
rec=json.loads((O/"CANDIDATE_BUILD.json").read_text())
assert rec["compiled"] and rec["within_icml_main_limit"]
assert not rec["undefined_references_or_citations"] and not rec["overfull_boxes"]
pages=list(range(1,rec["main_body_pages"]+1))+[14,15,rec["total_pages"]]
files={}
for page in sorted(set(pages)):
    target=D/f"page{page}"
    subprocess.run(["pdftoppm","-f",str(page),"-l",str(page),"-singlefile","-r","140","-png",str(B/"main.pdf"),str(target)],check=True)
    image=target.with_suffix(".png");files[str(image.relative_to(R))]=sha(image)
write(O/"RENDER_RECEIPT.json",{"complete":True,"pages":sorted(set(pages)),"pdf_sha256":sha(B/"main.pdf"),"files":files})
print("RENDERED",sorted(set(pages)),flush=True)
