"""Compile a separate review candidate; preserve paper/main.pdf."""
from pathlib import Path
import os,json,subprocess,hashlib,re,time
R=Path("/workspace");P=R/"paper";O=R/"reports/kda_system/capacity_chunk_tuning_20261112/paper_revision";B=O/"build_v2"
B.mkdir(parents=True,exist_ok=True)
receipt=json.loads((O/"SOURCE_REFINED.json").read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(P/"main.pdf")==receipt["old_pdf_sha256"]
assert sha(P/"evaluation_results.source.tex")==receipt["changed_source_sha256"]
env=os.environ.copy();env.update(TEXINPUTS=".:/workspace/paper:/workspace/paper/style:",BIBINPUTS="/workspace/paper:",BSTINPUTS="/workspace/paper//:")
started=time.monotonic()
steps=[["pdflatex","-interaction=nonstopmode","-halt-on-error",str(P/"main.tex")],["bibtex","main"],
       ["latexmk","-pdf","-g","-interaction=nonstopmode","-halt-on-error","-outdir="+str(B),str(P/"main.tex")]]
for i,cmd in enumerate(steps):
    result=subprocess.run(cmd,cwd=B,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (B/f"step{i}.log").write_text(result.stdout)
    if result.returncode:print(result.stdout[-12000:]);raise SystemExit(result.returncode)
subprocess.run(["pdftotext","-layout",str(B/"main.pdf"),str(B/"main.text.txt")],check=True)
log=(B/"main.log").read_text(errors="replace")
fatal=[l for l in log.splitlines() if (("undefined" in l and any(x in l for x in ["Citation","Reference","references","citations"])) or "multiply defined" in l)]
overfull=[l for l in log.splitlines() if "Overfull" in l]
text=(B/"main.text.txt").read_text();pages=text.split("\f")
if pages and not pages[-1].strip():pages.pop()
review=[i+1 for i,p in enumerate(pages) if "task capacity" in p.lower() or "workload-derived cpu" in p.lower()]
record={"compiled":True,"published":False,"pages":len(pages),"bytes":(B/"main.pdf").stat().st_size,"pdf_sha256":sha(B/"main.pdf"),
        "undefined_references_or_citations":fatal,"overfull_boxes":overfull,"review_pages":review,"wall_seconds":time.monotonic()-started,
        "source_receipt_sha256":sha(O/"SOURCE_REFINED.json"),"scope":"Capacity model and matched-contrast evidence; original primary results retained."}
(O/"CANDIDATE_BUILD_V2.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(record,indent=2),flush=True);assert not fatal and not overfull
