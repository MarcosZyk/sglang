"""Build a review candidate without replacing paper/main.pdf."""
import os, sys, json, re, subprocess, hashlib, time
from pathlib import Path
ROOT=Path("/workspace")
PAPER=ROOT/"paper"
REPORT=ROOT/"reports/kda_system/gpu_parameter_tuning_20261112/paper_revision"
BUILD=REPORT/"build"
BUILD.mkdir(parents=True,exist_ok=True)
env=os.environ.copy()
env["TEXINPUTS"]=".:/workspace/paper:/workspace/paper/style:"
env["BIBINPUTS"]="/workspace/paper:"
env["BSTINPUTS"]="/workspace/paper//:"
t=time.monotonic()
# Bootstrap our own .bbl so latexmk cannot reuse the archived paper's foreign .bbl.
bootstrap=[]
for step in (
    ["pdflatex","-interaction=nonstopmode","-halt-on-error",str(PAPER/"main.tex")],
    ["bibtex","main"]):
    r=subprocess.run(step,cwd=BUILD,env=env,text=True,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT)
    bootstrap.append(r.stdout)
    if r.returncode:
        (BUILD/"bootstrap.log").write_text("\n".join(bootstrap))
        print(r.stdout[-12000:]);sys.exit(r.returncode)
(BUILD/"bootstrap.log").write_text("\n".join(bootstrap))
cmd=["latexmk","-pdf","-g","-interaction=nonstopmode","-halt-on-error",
     "-outdir="+str(BUILD),str(PAPER/"main.tex")]
p=subprocess.run(cmd,cwd=BUILD,env=env,text=True,stdout=subprocess.PIPE,
                 stderr=subprocess.STDOUT)
(BUILD/"build.stdout.log").write_text(p.stdout)
if p.returncode:
    print(p.stdout[-18000:]);sys.exit(p.returncode)
pdf=BUILD/"main.pdf"
subprocess.run(["pdftotext","-layout",str(pdf),str(BUILD/"main.text.txt")],check=True)
info=subprocess.check_output(["pdfinfo",str(pdf)],text=True)
(BUILD/"main.pdfinfo.txt").write_text(info)
log=(BUILD/"main.log").read_text(errors="replace")
fatal=[]
for phrase in ("There were undefined references","There were undefined citations",
               "multiply defined","Citation ","Reference "):
    for line in log.splitlines():
        if phrase in line and ("undefined" in line or phrase=="multiply defined"):
            fatal.append(line)
if fatal:
    print(json.dumps({"fatal_reference_warnings":fatal},indent=2));sys.exit(2)
overfull=[]
lines=log.splitlines()
for i,line in enumerate(lines):
    if "Overfull" in line:
        overfull.append("\n".join(lines[i:i+4]))
text=(BUILD/"main.text.txt").read_text()
pages=text.split("\f")
if pages and not pages[-1].strip():pages.pop()
sections=("Introduction","Background: From Attention History",
          "Architecture-Aware KDA Execution","Keep feedback rows in registers",
          "Redesign outperforms the locally tuned GPU flow","Register and operand",
          "Related Work","Parameter-Only GPU-Flow Tuning","Worker Scaling and Cache Tuning")
page_map={title:[i+1 for i,page in enumerate(pages) if title in page]
          for title in sections}
receipts=json.loads((REPORT/"PREVIOUS_PAPER_RECEIPT.json").read_text())
original=REPORT/"previous_paper/main.pdf"
assert hashlib.sha256(original.read_bytes()).hexdigest()==receipts["hashes"]["main.pdf"]
source_sync=(PAPER/"main.tex").read_bytes()==(PAPER/"main.source.tex").read_bytes()
assert source_sync
summary={"compiled":True,"published":False,"pdf":str(pdf),
    "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "pages":len(pages),"bytes":pdf.stat().st_size,
    "pdf_sha256":hashlib.sha256(pdf.read_bytes()).hexdigest(),
    "original_pdf_preserved":True,"main_sources_synchronized":True,
    "undefined_references_or_citations":fatal,
    "overfull_boxes":overfull,"page_map":page_map,
    "wall_seconds":round(time.monotonic()-t,2)}
(REPORT/"CANDIDATE_BUILD.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
