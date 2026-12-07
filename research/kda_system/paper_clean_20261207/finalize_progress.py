"""Recompute and archive functional evidence, preserving rejected campaigns."""
from pathlib import Path
import subprocess,sys
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;ROOT=Path("/workspace/reports/kda_system/paper_clean_20261207")
steps=[
 ["summarize_mixed_validation.py",str(ROOT/"mixed_length_functional"),"--output",str(ROOT/"mixed_length_functional_validation.json")],
 ["verify_functional_protocol.py"],
 ["inventory.py"],
 ["host_background_diagnosis.py"],
 ["audit_progress.py",str(ROOT)],
 ["package_progress.py"],
 ["report_progress.py"]]
for step in steps:subprocess.run([sys.executable,str(HERE/step[0]),*step[1:]],check=True)
print("FUNCTIONAL_PROGRESS_FINALIZED",flush=True)
