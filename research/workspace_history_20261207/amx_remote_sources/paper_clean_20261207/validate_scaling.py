"""Numerical core-budget coverage using the fixed real 16K capture."""
from pathlib import Path
import subprocess,sys
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent
OUT=Path("/workspace/reports/kda_system/paper_clean_20261207")
for cores in (32,48,80):
 subprocess.run([sys.executable,str(HERE/"validate_captures.py"),
  "reports/kda_system/prefill_paper_20261203/captures/L16384.pt","--cores",str(cores),
  "--output",str(OUT/f"numeric_scaling_{cores}.json")],check=True)
print("CORE_BUDGET_NUMERIC_PASS",flush=True)
