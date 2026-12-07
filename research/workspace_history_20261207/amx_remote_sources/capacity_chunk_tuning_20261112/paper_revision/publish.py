"""Publish the visually reviewed local PDF, keeping previous sources/PDF."""
from pathlib import Path
import hashlib,json,shutil,os,datetime
R=Path("/workspace");P=R/"paper";O=R/"reports/kda_system/capacity_chunk_tuning_20261112/paper_revision"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
build=json.loads((O/"CANDIDATE_BUILD_V2.json").read_text());review=json.loads((O/"VISUAL_REVIEW.json").read_text());source=json.loads((O/"SOURCE_REFINED.json").read_text())
assert build["compiled"] and not build["undefined_references_or_citations"] and not build["overfull_boxes"]
assert review["passed"] and review["pdf_sha256"]==build["pdf_sha256"]==sha(O/"build_v2/main.pdf")
assert sha(P/"main.pdf")==source["old_pdf_sha256"]==sha(O/"previous_paper/main.pdf")
assert sha(P/"evaluation_results.source.tex")==source["changed_source_sha256"]
assert (P/"main.tex").read_bytes()==(P/"main.source.tex").read_bytes()
assert not (O/"PUBLISHED.json").exists()
temp=P/"main.capacity_publish.tmp.pdf";assert not temp.exists()
shutil.copy2(O/"build_v2/main.pdf",temp);os.chmod(temp,0o644);os.replace(temp,P/"main.pdf")
record={"complete":True,"published":True,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"pdf":"paper/main.pdf","pdf_sha256":sha(P/"main.pdf"),
        "bytes":(P/"main.pdf").stat().st_size,"pages":build["pages"],"mode":oct((P/"main.pdf").stat().st_mode&0o777),
        "capacity_pages":[13,14],"old_pdf_archived":"reports/kda_system/capacity_chunk_tuning_20261112/paper_revision/previous_paper/main.pdf",
        "source_receipt_sha256":sha(O/"SOURCE_REFINED.json"),"review_sha256":sha(O/"VISUAL_REVIEW.json"),"scope":"Add hardware-derived capacity model and matched parameter evidence. Preserve original frozen main comparison, source receipts and generated data."}
(O/"PUBLISHED.json").write_text(json.dumps(record,indent=2)+"\n");print(json.dumps(record,indent=2),flush=True)
