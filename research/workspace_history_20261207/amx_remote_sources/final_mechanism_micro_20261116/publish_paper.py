"""Install the reviewed paper PDF, retaining its exact predecessor and evidence."""
from micro_common import *
import shutil
P=R/"paper";V=O/"paper_revision";B=V/"build"
build=json.loads((V/"CANDIDATE_BUILD.json").read_text())
review=json.loads((V/"VISUAL_REVIEW.json").read_text())
render=json.loads((V/"RENDER_RECEIPT.json").read_text())
source=json.loads((V/"SOURCE_UPDATED.json").read_text())
audit=json.loads((O/"FINAL_DATA_AUDIT.json").read_text())
assert build["compiled"] and not build["undefined_references_or_citations"] and not build["overfull_boxes"]
assert review["passed"] and review["pdf_sha256"]==build["pdf_sha256"]==render["pdf_sha256"]==sha(B/"main.pdf")
assert review["pages"]==render["pages"]==build["review_pages"]
assert build["source_receipt_sha256"]==sha(V/"SOURCE_UPDATED.json")==audit["source_receipt_sha256"]
for relative,digest in render["files"].items():assert sha(R/relative)==digest,relative
for relative,digest in source["sources"].items():assert sha(R/relative)==digest,relative
assert audit["complete"] and audit["summary_sha256"]==sha(O/"MICRO_SUMMARY.json")
assert audit["matched_summary_sha256"]==sha(R/"reports/kda_system/tuned_amx_breakdown_20261116/BREAKDOWN_SUMMARY.json")
assert sha(P/"main.pdf")==source["old_pdf_sha256"]==sha(V/"previous_paper/main.pdf")
assert build["pages"]==24 and build["bytes"]==(B/"main.pdf").stat().st_size
pages=(B/"main.text.txt").read_text().split("\f")
assert "tab:matched-breakdown" not in "".join(pages)
assert "Matched profile latency" in pages[11]
assert "Matched breakdown at 64 cores" in pages[12]
assert "Deleting one technique" in pages[13]
assert "Mean target-phase latency" in pages[23]
assert not (V/"PUBLISHED.json").exists()
tmp=P/"main.mechanism_micro_publish.tmp.pdf";assert not tmp.exists()
shutil.copy2(B/"main.pdf",tmp);os.chmod(tmp,0o644);os.replace(tmp,P/"main.pdf")
assert sha(P/"main.pdf")==build["pdf_sha256"]
published={"complete":True,"published":True,"utc":utc(),"pdf":"paper/main.pdf","pdf_sha256":sha(P/"main.pdf"),
           "bytes":(P/"main.pdf").stat().st_size,"pages":build["pages"],"mode":oct(P.joinpath("main.pdf").stat().st_mode&0o777),
           "breakdown_table_page":12,"breakdown_figure_page":13,"mechanism_micro_figure_page":14,
           "microbenchmark_method_and_table_page":24,
           "old_pdf_archived":str((V/"previous_paper/main.pdf").relative_to(R)),
           "source_receipt_sha256":sha(V/"SOURCE_UPDATED.json"),"review_sha256":sha(V/"VISUAL_REVIEW.json"),
           "data_audit_sha256":sha(O/"FINAL_DATA_AUDIT.json"),"publisher_sha256":sha(Path(__file__)),
           "scope":"Matched tuned-GPU-flow CPU-port/AMX breakdown, common-C64 flow control, and final-C32 component microbenchmarks; all frozen observations and prior primary results preserved."}
write(V/"PUBLISHED.json",published);print(json.dumps(published,indent=2),flush=True)
