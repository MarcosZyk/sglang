"""Install the compiled, visually reviewed local paper PDF with archived predecessor."""
from common_breakdown import *
import shutil
P=R/"paper";V=O/"paper_revision";B=V/"build"
build=json.loads((V/"CANDIDATE_BUILD.json").read_text());review=json.loads((V/"VISUAL_REVIEW.json").read_text())
source=json.loads((V/"SOURCE_UPDATED.json").read_text());audit=json.loads((O/"FINAL_DATA_AUDIT.json").read_text())
assert build["compiled"] and not build["undefined_references_or_citations"] and not build["overfull_boxes"]
assert review["passed"] and review["pdf_sha256"]==build["pdf_sha256"]==sha(B/"main.pdf")
assert sha(P/"main.pdf")==source["old_pdf_sha256"]==sha(V/"previous_paper/main.pdf")
for f,h in source["sources"].items():assert sha(R/f)==h,f
assert audit["complete"] and audit["summary_sha256"]==sha(O/"BREAKDOWN_SUMMARY.json")
assert not (V/"PUBLISHED.json").exists()
tmp=P/"main.breakdown_publish.tmp.pdf";assert not tmp.exists()
shutil.copy2(B/"main.pdf",tmp);os.chmod(tmp,0o644);os.replace(tmp,P/"main.pdf")
rec={"complete":True,"published":True,"utc":utc(),"pdf":"paper/main.pdf","pdf_sha256":sha(P/"main.pdf"),
     "bytes":(P/"main.pdf").stat().st_size,"pages":build["pages"],"mode":oct((P/"main.pdf").stat().st_mode&0o777),
     "breakdown_text_page":12,"breakdown_figure_page":13,"breakdown_method_page":24,
     "old_pdf_archived":"reports/kda_system/tuned_amx_breakdown_20261116/paper_revision/previous_paper/main.pdf",
     "source_receipt_sha256":sha(V/"SOURCE_UPDATED.json"),"review_sha256":sha(V/"VISUAL_REVIEW.json"),
     "data_audit_sha256":sha(O/"FINAL_DATA_AUDIT.json"),
     "scope":"Matched tuned-port/AMX stage evidence and same-C64 flow controls. All prior numerical evidence retained."}
write(V/"PUBLISHED.json",rec);print(json.dumps(rec,indent=2),flush=True)
