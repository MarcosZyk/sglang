"""Functional validation of the diagnostics; these files contain no performance table."""
from pathlib import Path
import subprocess,sys
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;OUT=Path("/workspace/reports/kda_system/paper_clean_20261207")
for kind in ("l1","cold"):
 cmd=[sys.executable,str(HERE/"diagnostics.py"),"--kind",kind,"--load","0","--wait","ACTIVE",
      "--output",str(OUT/f"diagnostic_{kind}_validation.json"),"--validate-only"]
 if kind=="cold":cmd += ["--captures",str(OUT/"decode_capture_validation/load0/captures")]
 subprocess.run(cmd,check=True)
subprocess.run([sys.executable,str(HERE/"validate_captures.py"),
 str(OUT/"decode_capture_validation/load0/captures"),"--cores","64",
 "--output",str(OUT/"numeric_decode_all_batches.json")],check=True)
subprocess.run([sys.executable,str(HERE/"flops.py"),"--capture",
 str(OUT/"stage0_v6/load0/captures/l0_s9/prefill.pt")],check=True)
print("FUNCTIONAL_DIAGNOSTICS_PASS",flush=True)
