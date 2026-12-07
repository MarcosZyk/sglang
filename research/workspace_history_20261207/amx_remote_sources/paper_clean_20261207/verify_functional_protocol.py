"""Check the real rejected/functional campaigns cannot unlock formal statistics."""
from pathlib import Path
import hashlib,json,py_compile,subprocess,sys
assert Path("/.dockerenv").exists()
HERE=Path(__file__).resolve().parent;ROOT=Path("/workspace/reports/kda_system/paper_clean_20261207")
result={"complete":False,"validation_only":True,"publication_pass":False,"checks":{},
 "retained_validation_entry_failure":{"script":"validate_captures.py","mode":"--buffers-only","exit_code":1,
 "error":"NameError: name 'call' is not defined","resolution":"Move graph-call helpers outside the skipped numeric loop; buffer-only mode rerun separately. No timing or kernel acceptance came from this failed entry."}}
for path in HERE.glob("*.py"):py_compile.compile(str(path),doraise=True)
for name,command,expected in (
 ("functional_statistics_rejected",[sys.executable,str(HERE/"analyze.py"),str(ROOT/"mixed_length_functional")],"functional validation has no accepted latency statistics"),
 ("rejected_stage0_blocks_scan",[sys.executable,str(HERE/"campaign.py"),"--stage","adjudication","--run","MUST_NOT_BE_CREATED","--stage0-root",str(ROOT/"stage0_v6")],"Stage0 rejected"),
 ("missing_stage0_blocks_scan",[sys.executable,str(HERE/"campaign.py"),"--stage","adjudication","--run","MUST_NOT_BE_CREATED"],"Formal campaign requires --stage0-root")):
 r=subprocess.run(command,text=True,capture_output=True)
 assert r.returncode!=0 and expected in r.stdout+r.stderr,(name,r.returncode,r.stdout,r.stderr)
 result["checks"][name]={"pass":True,"returncode":r.returncode,"reason":expected}
assert not (ROOT/"MUST_NOT_BE_CREATED").exists()
result["checks"]["python_syntax"]={"pass":True}
result["complete"]=True
result["source_sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")}
target=ROOT/"functional_protocol_checks.json";assert not target.exists()
target.write_text(json.dumps(result,indent=2)+"\n")
print("FUNCTIONAL_PROTOCOL_CHECKS_PASS",list(result["checks"]),flush=True)
