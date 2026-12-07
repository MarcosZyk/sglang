"""Move superseded convolution-report manuscript sources into the engineering archive."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

assert Path("/.dockerenv").exists()
ROOT = Path("/workspace")
PAPER = ROOT / "paper"
ARCHIVE = ROOT / "research/kda_system/short_conv_20261127/archive_paper_report_20261127"
main = (PAPER / "main.tex").read_text()
assert r"\input{common_conv_20261127.source}" in main
assert r"\input{short_conv_20261127.source}" not in main
assert (PAPER / "main.pdf").exists()
assert not ARCHIVE.exists()
sources = [PAPER / "short_conv_20261127.source.tex"]
sources += sorted((PAPER / "generated").glob("short_conv_20261127_*.tex"))
sources += [PAPER / "main.pre_common_conv_20261127.tex",
            PAPER / "main.pre_common_conv_20261127.pdf"]
assert all(p.exists() for p in sources)
ARCHIVE.mkdir(parents=True)
rows = []
for src in sources:
    rel = src.relative_to(PAPER)
    dst = ARCHIVE / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    shutil.move(str(src), str(dst))
    rows.append(dict(original=str(rel), archived=str(dst.relative_to(ROOT)), sha256=digest))
receipt = dict(complete=True, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               scope="Superseded short-convolution paper report moved to engineering history",
               files=rows)
(ARCHIVE / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
