"""Compile a review candidate and count ICML main-body pages."""
from common import *
import subprocess
rec=json.loads((O/"SOURCE_UPDATED.json").read_text())
assert sha(P/"main.pdf")==rec["old_pdf_sha256"]
for relative,digest in rec["sources"].items():assert sha(R/relative)==digest,relative
B=O/"build";B.mkdir(exist_ok=True)
env=os.environ.copy();env.update(TEXINPUTS=".:/workspace/paper:/workspace/paper/style:",BIBINPUTS="/workspace/paper:",BSTINPUTS="/workspace/paper//:")
start=time.monotonic()
steps=[["pdflatex","-interaction=nonstopmode","-halt-on-error",str(P/"main.tex")],["bibtex","main"],
       ["latexmk","-pdf","-g","-interaction=nonstopmode","-halt-on-error","-outdir="+str(B),str(P/"main.tex")]]
for i,cmd in enumerate(steps):
    cp=subprocess.run(cmd,cwd=B,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (B/f"step{i}.log").write_text(cp.stdout)
    if cp.returncode:print(cp.stdout[-2500:]);raise SystemExit(cp.returncode)
subprocess.run(["pdftotext","-layout",str(B/"main.pdf"),str(B/"main.text.txt")],check=True)
log=(B/"main.log").read_text(errors="replace")
fatal=[l for l in log.splitlines() if ("undefined" in l and any(t in l for t in ["Citation","Reference","references","citations"])) or "multiply defined" in l]
overfull=[l for l in log.splitlines() if "Overfull" in l]
pages=(B/"main.text.txt").read_text().split("\f")
if not pages[-1].strip():pages.pop()
impact=next(i+1 for i,p in enumerate(pages) if re.search(r"^\s*Impact Statement\b",p,re.M))
reference=next(i+1 for i,p in enumerate(pages) if re.search(r"^\s*References\b",p,re.M))
appendix=next(i+1 for i,p in enumerate(pages) if "A. Worked Memory Example" in p)
outline=[]
for i,p in enumerate(pages):
    headers=[l.strip() for l in p.splitlines() if re.match(r"^\s*(?:[1-7]\.(?:\d+\.)?|[A-Z]\.(?:\d+\.)?)\s+[A-Z]",l)]
    outline.append({"page":i+1,"words":len(p.split()),"headers":headers})
result={"compiled":True,"published":False,"pdf_sha256":sha(B/"main.pdf"),"bytes":(B/"main.pdf").stat().st_size,
        "total_pages":len(pages),"main_body_pages":impact-1,"references_start_page":reference,"appendix_start_page":appendix,
        "within_icml_main_limit":impact-1<=8,"undefined_references_or_citations":fatal,"overfull_boxes":overfull,
        "source_receipt_sha256":sha(O/"SOURCE_UPDATED.json"),"wall_seconds":time.monotonic()-start,"outline":outline}
write(O/"CANDIDATE_BUILD.json",result);print(json.dumps({k:v for k,v in result.items() if k!="outline"},indent=2),flush=True)
assert not fatal
