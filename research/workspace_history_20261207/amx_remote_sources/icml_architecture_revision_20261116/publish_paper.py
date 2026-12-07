"""Publish the visually reviewed ICML architecture revision after provenance checks."""
from common import *
import shutil, subprocess, tempfile

B = O / "build"
build = json.loads((O / "CANDIDATE_BUILD.json").read_text())
source = json.loads((O / "SOURCE_UPDATED.json").read_text())
render = json.loads((O / "RENDER_RECEIPT.json").read_text())
review = json.loads((O / "VISUAL_REVIEW.json").read_text())
audit = json.loads((O / "FINAL_DATA_AUDIT.json").read_text())
archive = json.loads((O / "ARCHIVE.json").read_text())

assert build["compiled"] and build["within_icml_main_limit"]
assert not build["undefined_references_or_citations"] and not build["overfull_boxes"]
assert build["main_body_pages"] <= 8
assert source["complete"] and render["complete"] and review["passed"] and audit["complete"]
assert archive["complete"] and not (O / "PUBLISHED.json").exists()
assert build["pdf_sha256"] == render["pdf_sha256"] == review["pdf_sha256"] == sha(B / "main.pdf")
assert build["source_receipt_sha256"] == audit["source_receipt_sha256"] == review["source_receipt_sha256"] == sha(O / "SOURCE_UPDATED.json")
assert render["pages"] == review["pages"]
assert set(range(1, build["main_body_pages"] + 1)).issubset(set(review["pages"]))
assert render["files"] == review["files"]

assert inputs() == source["sources"], "Included source set changed after compilation"
for relative, digest in source["sources"].items():
    assert sha(R / relative) == digest, relative
for relative, digest in render["files"].items():
    assert sha(R / relative) == digest, relative
for relative, digest in archive["files"].items():
    assert sha(O / "previous_paper" / relative) == digest, relative
    if relative.startswith("generated/"):
        assert sha(P / relative) == digest, relative
for relative, digest in audit["summary_hashes"].items():
    assert sha(R / relative) == digest, relative
assert sha(S / "audit_evidence.py") == audit["audit_source_sha256"]
assert audit["hardware_storage_extents_verified"] and audit["services_restoration_verified"]
assert audit["residual_time_attribution_corrected"] and audit["long_BF16_complete_ratio_retained"] < 1

predecessor = "2d2b4079390c1dbc8b1614d4c40ad944349a8dc87bed6b177fcd594076860957"
assert source["old_pdf_sha256"] == archive["old_pdf_sha256"] == predecessor
assert sha(P / "main.pdf") == predecessor == sha(O / "previous_paper/main.pdf")
assert build["bytes"] == (B / "main.pdf").stat().st_size
pages = (B / "main.text.txt").read_text().split("\f")
if not pages[-1].strip():
    pages.pop()
assert len(pages) == build["total_pages"] == 21
assert build["main_body_pages"] == 8
assert build["references_start_page"] == 9 and build["appendix_start_page"] == 12
assert re.search(r"^\s*Impact Statement\b", pages[8], re.M)
assert re.search(r"^\s*References\b", pages[8], re.M)
assert "A. Worked Memory Example" in pages[11]
info = subprocess.run(["pdfinfo", str(B / "main.pdf")], check=True, capture_output=True, text=True).stdout
assert int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1)) == len(pages)
assert "tab:matched-breakdown" not in "".join(pages)

fd, tmpname = tempfile.mkstemp(prefix=".main.icml_architecture_", suffix=".tmp.pdf", dir=P)
os.close(fd)
tmp = Path(tmpname)
try:
    shutil.copy2(B / "main.pdf", tmp)
    os.chmod(tmp, 0o644)
    assert sha(tmp) == build["pdf_sha256"]
    os.replace(tmp, P / "main.pdf")
finally:
    if tmp.exists():
        tmp.unlink()
assert sha(P / "main.pdf") == build["pdf_sha256"]

published = {
    "complete": True, "published": True, "utc": utc(),
    "pdf": "paper/main.pdf", "pdf_sha256": sha(P / "main.pdf"),
    "bytes": (P / "main.pdf").stat().st_size,
    "main_body_pages": build["main_body_pages"], "total_pages": build["total_pages"],
    "references_start_page": build["references_start_page"],
    "appendix_start_page": build["appendix_start_page"],
    "mode": oct((P / "main.pdf").stat().st_mode & 0o777),
    "old_pdf_sha256": predecessor,
    "old_pdf_archived": str((O / "previous_paper/main.pdf").relative_to(R)),
    "source_receipt_sha256": sha(O / "SOURCE_UPDATED.json"),
    "build_receipt_sha256": sha(O / "CANDIDATE_BUILD.json"),
    "render_receipt_sha256": sha(O / "RENDER_RECEIPT.json"),
    "review_sha256": sha(O / "VISUAL_REVIEW.json"),
    "data_audit_sha256": sha(O / "FINAL_DATA_AUDIT.json"),
    "publisher_sha256": sha(Path(__file__)),
    "resolved_citation_keys": source["resolved_citations"],
    "reviewed_pages": review["pages"],
    "page_pointers": {
        "architecture_and_motivation": 3,
        "CPU_cost_model_and_AMX_design": 4,
        "GPU_and_AMX_dataflows": 5,
        "pseudocode_and_raw_latency_tables": 6,
        "matched_breakdown": 7,
        "component_effects_and_related_work": 8,
        "detailed_microbenchmark_protocol": 21
    },
    "scope": "Academic revision centered on the AMX opportunity, GPU/AMX interfaces, paired execution models, AMX dataflow, and fair tuned-port evidence; benchmark data and generated numerical artifacts preserved."
}
write(O / "PUBLISHED.json", published)
print(json.dumps(published, indent=2), flush=True)
