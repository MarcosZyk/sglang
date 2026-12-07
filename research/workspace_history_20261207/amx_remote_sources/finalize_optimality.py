"""Finalize current model-guided evidence, audits and a verified artifact.
Default uses the compiled/rendered manuscript. --rebuild regenerates figures/PDF.
Neither path reruns kernel/layer timings or refits the frozen policy.
"""
from pathlib import Path
import argparse,hashlib,json,os,subprocess,tarfile,tempfile
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/optimality';env=os.environ.copy();env['LD_PRELOAD']=''
a=argparse.ArgumentParser(description=__doc__);a.add_argument('--rebuild',action='store_true');args=a.parse_args()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(command,name):
 print('RUN',' '.join(command),flush=True)
 x=subprocess.run(command,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 (r/name).write_text(x.stdout)
 if x.returncode:print(x.stdout[-14000:],flush=True);raise RuntimeError(command)
 print(x.stdout[-1600:],flush=True)
run(['python','research/kda_system/optimality_analyze.py'],'final_timing_audit.log')
run(['python','research/kda_system/mechanism_model_analyze.py'],'final_historical_model_audit.log')
if args.rebuild:run(['python','research/kda_system/build_mechanism_manuscript.py'],'final_build.log')
run(['python','research/kda_system/presentation_audit.py'],'final_presentation_audit.log')
run(['python','research/kda_system/optimality_artifact_audit.py'],'final_new_artifact_audit.log')
run(['python','research/kda_system/latency_audit.py'],'final_historical_latency_audit.log')
visual=r/'visual_review.json';current_visual=False
if visual.exists():
 z=json.loads(visual.read_text());current_visual=z['complete'] and z['pdf_sha256']==sha(root/'paper/main.pdf')
 if current_visual:
  for p,d in z['reviewed_outputs'].items():assert sha(root/p)==d,p
 print('CURRENT VISUAL REVIEW',current_visual,flush=True)
run(['python','research/kda_system/final_audit.py'],'final_workspace_audit.log')
run(['python','research/kda_system/package_artifact.py'],'final_package.log')
archive=root/'reports/kda_system/amx_kda_icml_artifact.tar.gz'
with tempfile.TemporaryDirectory(prefix='kda_optimality_verify_') as name:
 dest=Path(name)
 with tarfile.open(archive,'r:gz') as tar:
  for member in tar.getmembers():
   p=Path(member.name);assert not p.is_absolute() and '..' not in p.parts and member.isfile()
  tar.extractall(dest,filter='data')
 run(['python','research/kda_system/verify_package.py','--root',str(dest)],'final_package_verify.log')
receipt=json.loads((root/'reports/kda_system/package_receipt.json').read_text())
receipt.update(pdf_path='paper/main.pdf',pdf_sha256=sha(root/'paper/main.pdf'),summary_sha256=sha(r/'summary.json'),policy_sha256=sha(r/'policy.json'),new_audit_sha256=sha(r/'artifact_audit.json'),current_visual_review=current_visual,new_benchmarks=False,policy_retuned=False)
(r/'package_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print('OPTIMALITY WORK FINALIZED',json.dumps(receipt,indent=2),flush=True)
