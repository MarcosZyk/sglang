from pathlib import Path
import datetime,hashlib,json,shutil
assert Path("/.dockerenv").exists()
R=Path("/workspace");D=R/"reports/paper_explainer_20261111";D.mkdir(parents=True,exist_ok=True)
B=D/"original_paper"
assert not B.exists(),"An archived paper already exists; do not overwrite"
shutil.copytree(R/"paper",B)
files=list(B.rglob("*"))
receipt=dict(complete=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope="Original paper sources, figures and main.pdf archived before reader-oriented revision",hashes={str(p.relative_to(B)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()})
(D/"ORIGINAL_PAPER_RECEIPT.json").write_text(json.dumps(receipt,indent=2)+"\n")
print("ARCHIVED ORIGINAL PAPER",len(receipt["hashes"]),flush=True)
