"""Copy build/review tooling into a new revision without touching old receipts."""
from pathlib import Path
import ast,json,hashlib
assert Path("/.dockerenv").exists()
R=Path("/workspace");old=R/"research/kda_system/cache_tuning_20261111/paper_revision";new=R/"research/kda_system/gpu_parameter_tuning_20261112/paper_revision"
changes={}
for name in ["build.py","render_review.py"]:
    text=(old/name).read_text().replace("cache_tuning_20261111/paper_revision","gpu_parameter_tuning_20261112/paper_revision")
    if name=="build.py":
        text=text.replace('"Complete prefill improvement","The contribution of cache",','"Redesign outperforms the locally tuned GPU flow","Register and operand",')
        text=text.replace('"Related Work","Worker Scaling and Cache Tuning")','"Related Work","Parameter-Only GPU-Flow Tuning","Worker Scaling and Cache Tuning")')
    ast.parse(text);p=new/name;assert not p.exists();p.write_text(text)
    changes[name]={"original_sha256":hashlib.sha256((old/name).read_bytes()).hexdigest(),"new_sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
(R/"reports/kda_system/gpu_parameter_tuning_20261112/paper_revision/BUILD_TOOL_DERIVATION.json").write_text(json.dumps({"complete":True,"changes":changes},indent=2)+"\n")
print("BUILD/REVIEW TOOLS COPIED",flush=True)
