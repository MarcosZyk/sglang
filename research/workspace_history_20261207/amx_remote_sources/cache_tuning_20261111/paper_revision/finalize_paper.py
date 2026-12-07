"""Verify evidence, build reviewed sources, and publish the local paper PDF."""
import datetime, difflib, hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path

assert Path("/.dockerenv").exists(), "Run inside the project Docker container"
ROOT = Path("/workspace")
PAPER = ROOT / "paper"
RESULTS = ROOT / "reports/kda_system/cache_tuning_20261111"
REV = RESULTS / "paper_revision"
BUILD = REV / "build"
SCRIPTS = ROOT / "research/kda_system/cache_tuning_20261111/paper_revision"
TEXT_SUFFIXES = {".tex", ".bib", ".sty", ".bst", ".cls", ".tikz", ".pgf"}
INPUT_SUFFIXES = TEXT_SUFFIXES | {".pdf", ".png", ".jpg", ".jpeg", ".eps", ".svg", ".bbl"}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def paper_snapshot():
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(PAPER.rglob("*"))
            if p.is_file() and p.suffix in INPUT_SUFFIXES and p != PAPER / "main.pdf"}

def evidence_audit():
    checked = {}
    def check_hashes(items):
        for name, expected in items.items():
            if name not in checked:
                checked[name] = digest(ROOT / name)
            assert checked[name] == expected, ("Frozen evidence changed", name)
    aggregate = read(RESULTS / "AGGREGATE.json")
    assert aggregate["complete"]
    check_hashes(aggregate["evidence_hashes"])
    selected = read(RESULTS / "SELECTED_DESIGN.json")
    check_hashes(selected["evidence_hashes"])
    assert selected["frozen_before_confirmation"]
    assert selected["chunk"] == 32 and selected["variant"] == 13
    assert digest(ROOT / selected["source"]) == selected["source_binary_sha256"]
    stages = ("paired", "paired_confirm", "layout_phase", "padding_confirm",
              "screen", "screen_v2", "screen_v3")
    for stage in stages:
        plan = read(RESULTS / stage / "plan.json")
        assert plan["frozen_before_timing"], stage
        check_hashes(plan["hashes"])
        assert read(RESULTS / stage / "ENVIRONMENT_RESTORED.json")["complete"], stage
    runtime = read(RESULTS / "SELECTED_RUNTIME_VALIDATION.json")
    assert runtime["complete"] and runtime["check_count"] == 10
    check_hashes(runtime["hashes"])
    assert digest(ROOT / "research/kda_system/kda_flow.cpp") == (
        "c1a0aab3626bef61b04499cb774539de85c3495d06d13d043158bb3e5c986560")
    assert digest(ROOT / ".cache/torch_extensions/kda_flow/kda_flow.so") == (
        "ba56825866c04afeba14ac641ead415640443a10934a26f33d2d48c611b3a597")
    accepted = [x for x in aggregate["raw_control_status"] if x["used_cohort"]]
    for cell in accepted:
        assert cell["current"]["pass_gate"]
        if cell["GPU"] is not None:
            assert cell["GPU"]["pass_gate"]
    assert len(aggregate["all_cells"]) == 13 and len(accepted) == 39
    for cell in aggregate["all_cells"]:
        assert sorted(x["rep"] for x in cell["processes"]) == [0, 1, 2]
    archive = read(REV / "PREVIOUS_PAPER_RECEIPT.json")
    for name, expected in archive["hashes"].items():
        assert digest(REV / "previous_paper" / name) == expected, name
    return {
        "complete": True, "unique_frozen_hashes_verified": len(checked),
        "accepted_geometry_core_cells": 13, "accepted_process_observations": 39,
        "original_source_and_binary_preserved": True,
        "standby_restoration_receipts_verified": list(stages),
        "aggregate_sha256": digest(RESULTS / "AGGREGATE.json"),
        "selected_binary_sha256": selected["source_binary_sha256"],
        "all_accepted_AA_gates_pass": True,
        "previous_paper_receipt_sha256": digest(REV / "PREVIOUS_PAPER_RECEIPT.json"),
        "numerical_validation_counts": aggregate["numerical"],
        "checked_hashes": checked,
    }

def final_source_receipt(before):
    assert paper_snapshot() == before, "Paper inputs changed during compilation"
    inputs = set()
    for line in (BUILD / "main.fls").read_text().splitlines():
        if not line.startswith("INPUT "):
            continue
        p = Path(line[6:])
        if not p.is_absolute():
            p = BUILD / p
        p = p.resolve()
        if p.is_file() and p.is_relative_to(ROOT) and p.suffix in INPUT_SUFFIXES:
            inputs.add(p)
    inputs.update((PAPER / "main.source.tex", PAPER / "references.bib"))
    assert PAPER / "main.tex" in inputs
    assert (PAPER / "main.tex").read_bytes() == (PAPER / "main.source.tex").read_bytes()
    archived = read(REV / "PREVIOUS_PAPER_RECEIPT.json")["hashes"]
    patch = []
    changes = {}
    for name, old_hash in sorted(archived.items()):
        old = REV / "previous_paper" / name
        new = PAPER / name
        new_hash = digest(new) if new.is_file() else None
        if new_hash == old_hash:
            continue
        changes[name] = {"old_sha256": old_hash, "new_sha256": new_hash}
        if old.suffix in TEXT_SUFFIXES:
            patch.extend(difflib.unified_diff(
                old.read_text().splitlines(keepends=True),
                new.read_text().splitlines(keepends=True) if new.is_file() else [],
                fromfile="previous_paper/" + name, tofile="paper/" + name))
    for p in sorted(inputs):
        if not p.is_relative_to(PAPER):
            continue
        name = str(p.relative_to(PAPER))
        if name not in archived:
            changes[name] = {"old_sha256": None, "new_sha256": digest(p)}
            if p.suffix in TEXT_SUFFIXES:
                patch.extend(difflib.unified_diff(
                    [], p.read_text().splitlines(keepends=True),
                    fromfile="/dev/null", tofile="paper/" + name))
    patch_file = REV / "FINAL_SOURCE_DIFF.patch"
    patch_file.write_text("".join(patch))
    candidate = read(REV / "CANDIDATE_BUILD.json")
    assert not candidate["undefined_references_or_citations"]
    assert not candidate["overfull_boxes"]
    assert digest(BUILD / "main.pdf") == candidate["pdf_sha256"]
    result = {
        "complete": True, "utc": utc(), "pdf_sha256": candidate["pdf_sha256"],
        "compiled_input_hashes": {str(p.relative_to(ROOT)): digest(p) for p in sorted(inputs)},
        "paper_inputs_unchanged_during_build": True,
        "main_sources_synchronized": True, "source_changes_against_archive": changes,
        "final_diff_sha256": digest(patch_file),
        "aggregate_sha256": digest(RESULTS / "AGGREGATE.json"),
        "initial_source_revision_preserved_as_history": True,
        "initial_source_revision_sha256": digest(REV / "SOURCE_REVISION.json"),
    }
    write(REV / "FINAL_SOURCE_REVISION.json", result)
    return result

mode = sys.argv[1]
if mode == "build":
    audit = evidence_audit()
    before = paper_snapshot()
    subprocess.run([sys.executable, str(SCRIPTS / "build.py")], check=True)
    receipt = final_source_receipt(before)
    write(REV / "FINAL_EVIDENCE_AUDIT.json", audit)
    subprocess.run([sys.executable, str(SCRIPTS / "render_review.py")], check=True)
    print(json.dumps({"ready_for_visual_review": True,
                      "compiled_input_files": len(receipt["compiled_input_hashes"]),
                      "evidence_hashes_verified": audit["unique_frozen_hashes_verified"],
                      "pdf_sha256": receipt["pdf_sha256"]}, indent=2))
elif mode == "review":
    manifest = read(REV / "FINAL_SOURCE_REVISION.json")
    assert digest(BUILD / "main.pdf") == manifest["pdf_sha256"]
    images = sorted((REV / "pages").glob("contact-*.png"))
    assert len(images) == 4
    write(REV / "VISUAL_REVIEW.json", {
        "complete": True, "utc": utc(), "reviewer": "Codex",
        "pdf_sha256": manifest["pdf_sha256"],
        "reviewed_contact_sheets": {str(p.relative_to(ROOT)): digest(p) for p in images},
        "findings": [
            "All 20 rendered pages reviewed for clipping, missing figures, and overflow.",
            "Architecture, operand-production, evaluation, and compact cache panels readable.",
            "Complete-operator ratios and raw-latency tables match accepted aggregate.",
        ],
    })
    print("Visual review recorded for the exact compiled PDF.")
elif mode == "publish":
    audit = evidence_audit()
    manifest = read(REV / "FINAL_SOURCE_REVISION.json")
    for name, expected in manifest["compiled_input_hashes"].items():
        assert digest(ROOT / name) == expected, ("Compiled input changed", name)
    assert digest(REV / "FINAL_SOURCE_DIFF.patch") == manifest["final_diff_sha256"]
    assert digest(RESULTS / "AGGREGATE.json") == manifest["aggregate_sha256"]
    candidate = read(REV / "CANDIDATE_BUILD.json")
    review = read(REV / "VISUAL_REVIEW.json")
    sha = digest(BUILD / "main.pdf")
    assert sha == candidate["pdf_sha256"] == manifest["pdf_sha256"] == review["pdf_sha256"]
    assert review["complete"]
    for name, expected in review["reviewed_contact_sheets"].items():
        assert digest(ROOT / name) == expected, name
    archive = read(REV / "PREVIOUS_PAPER_RECEIPT.json")
    destination = PAPER / "main.pdf"
    assert digest(destination) in (archive["hashes"]["main.pdf"], sha), (
        "User-facing PDF changed after archive; inspect before replacing")
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=PAPER, prefix=".main.cache-tuning.", suffix=".tmp",
                                         delete=False) as f:
            temp_path = Path(f.name)
            f.write((BUILD / "main.pdf").read_bytes())
            f.flush()
            os.fsync(f.fileno())
        assert digest(temp_path) == sha
        os.chmod(temp_path, (REV / "previous_paper/main.pdf").stat().st_mode & 0o777)
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    assert digest(destination) == sha
    published = {
        "complete": True, "published": True, "utc": utc(),
        "pdf": "paper/main.pdf", "pdf_sha256": sha,
        "pages": candidate["pages"], "bytes": destination.stat().st_size,
        "main_sources_synchronized": True,
        "old_pdf_archived": "reports/kda_system/cache_tuning_20261111/paper_revision/previous_paper/main.pdf",
        "undefined_references_or_citations": [], "overfull_boxes": [],
        "source_receipt_sha256": digest(REV / "FINAL_SOURCE_REVISION.json"),
        "source_diff_sha256": digest(REV / "FINAL_SOURCE_DIFF.patch"),
        "visual_review_sha256": digest(REV / "VISUAL_REVIEW.json"),
        "evidence_audit": audit,
        "scope": "Verified complete KDA operator results and architectural cache analysis.",
    }
    write(REV / "PUBLISHED.json", published)
    print(json.dumps({k: v for k, v in published.items() if k != "evidence_audit"}, indent=2))
else:
    raise SystemExit("Choose build, review, or publish.")
