from pathlib import Path
import hashlib,json,datetime,os,re,time
R=Path("/workspace");assert Path("/.dockerenv").exists()
P=R/"paper";S=R/"research/kda_system/icml_architecture_revision_20261116";O=R/"reports/kda_system/icml_architecture_revision_20261116"
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(f,data):f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(data,indent=2)+"\n")
def resolve(name):
    for f in [P/name,P/(name+".tex")]:
        if f.is_file():return f
    raise FileNotFoundError(name)
def inputs():
    seen={}
    def visit(f):
        relative=str(f.relative_to(R))
        if relative in seen:return
        seen[relative]=sha(f)
        for name in re.findall(r"\\input\{([^}]+)\}",f.read_text()):visit(resolve(name))
    visit(P/"main.tex")
    for f in [P/"main.source.tex",P/"references.bib",*sorted((P/"style").glob("*"))]:
        if f.is_file():seen[str(f.relative_to(R))]=sha(f)
    return seen
