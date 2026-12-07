"""Compile into a separate review directory; retain the previously published main.pdf."""
from micro_common import *
import subprocess,re
P=R/"paper";V=O/"paper_revision";B=V/"build";B.mkdir(parents=True,exist_ok=True)
receipt=json.loads((V/"SOURCE_UPDATED.json").read_text())
assert sha(P/"main.pdf")==receipt["old_pdf_sha256"]
for f,h in receipt["sources"].items():assert sha(R/f)==h,f
env=os.environ.copy()
env.update(TEXINPUTS=".:/workspace/paper:/workspace/paper/style:",BIBINPUTS="/workspace/paper:",BSTINPUTS="/workspace/paper//:")
started=time.monotonic()
steps=[["pdflatex","-interaction=nonstopmode","-halt-on-error",str(P/"main.tex")],["bibtex","main"],
       ["latexmk","-pdf","-g","-interaction=nonstopmode","-halt-on-error","-outdir="+str(B),str(P/"main.tex")]]
for i,cmd in enumerate(steps):
    x=subprocess.run(cmd,cwd=B,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (B/f"step{i}.log").write_text(x.stdout)
    if x.returncode:print(x.stdout[-12000:]);raise SystemExit(x.returncode)
subprocess.run(["pdftotext","-layout",str(B/"main.pdf"),str(B/"main.text.txt")],check=True)
log=(B/"main.log").read_text(errors="replace")
fatal=[l for l in log.splitlines() if ("undefined" in l and any(t in l for t in ["Citation","Reference","references","citations"])) or "multiply defined" in l]
overfull=[l for l in log.splitlines() if "Overfull" in l]
text=(B/"main.text.txt").read_text();pages=text.split("\f")
if pages and not pages[-1].strip():pages.pop()
review=[i+1 for i,p in enumerate(pages) if any(t in re.sub(r"\s+"," ",p.lower()) for t in ["breaking down the architectural","additive execution breakdown","matched breakdown method","additive matched profile","microbenchmarks explain register","deleting one technique","final-policy component","confirmed same-pointer","matched profile latency","mean target-phase latency"])]
rec={"compiled":True,"published":False,"pages":len(pages),"bytes":(B/"main.pdf").stat().st_size,"pdf_sha256":sha(B/"main.pdf"),
     "undefined_references_or_citations":fatal,"overfull_boxes":overfull,"review_pages":review,
     "source_receipt_sha256":sha(V/"SOURCE_UPDATED.json"),"wall_seconds":time.monotonic()-started}
write(V/"CANDIDATE_BUILD.json",rec);print(json.dumps(rec,indent=2),flush=True)
assert not fatal and not overfull
