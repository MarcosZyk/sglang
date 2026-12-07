"""Finalize the model manuscript, audit original/new evidence and verify the updated archive."""
from pathlib import Path
import hashlib,json,os,re,shutil,subprocess,tarfile,tempfile
assert Path('/.dockerenv').exists()
root=Path('/workspace');r=root/'reports/kda_system/mechanism_model';env=os.environ.copy();env['LD_PRELOAD']=''
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(args,log):
    print('RUN',' '.join(args),flush=True)
    x=subprocess.run(args,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (r/log).write_text(x.stdout)
    if x.returncode:print(x.stdout[-12000:],flush=True);raise RuntimeError(args)
    print(x.stdout[-2500:],flush=True)
archive=root/'reports/kda_system/amx_kda_icml_artifact.tar.gz';prior=archive.with_name('amx_kda_icml_artifact.pre_mechanism_models.tar.gz')
if archive.exists() and not prior.exists():shutil.copy2(archive,prior)
run(['python','research/kda_system/mechanism_model_analyze.py'],'final_model_audit.log')
run(['python','research/kda_system/build_mechanism_manuscript.py'],'final_manuscript_build.log')
x=json.loads((r/'manuscript_layout.json').read_text());assert not x['overfull_lines'] and not x['undefined']
subprocess.run(['pdftoppm','-f','3','-l','3','-scale-to','1500','-singlefile','-png',str(root/'paper/main.pdf'),str(r/'model_page3')],check=True)
model=(root/'paper/mechanism_model.source.tex').read_text();details=(root/'paper/mechanism_model_details.source.tex').read_text()
assert all(label in model for label in ['eq:gpu-model','eq:cpu-model','eq:layout-crossover','eq:chunk-model'])
assert all(label in details for label in ['eq:model-error-bound','sec:model-details'])
text=subprocess.check_output(['pdftotext',str(root/'paper/main.pdf'),'-'],text=True)
for phrase in ['GPU: cooperative tile execution','AMX CPU: operand production','0.988','1.047','8.2','19.5']:assert phrase in re.sub(r'\s+',' ',text),phrase
run(['python','research/kda_system/presentation_audit.py'],'final_presentation_audit.log')
run(['python','research/kda_system/latency_audit.py'],'final_latency_audit.log')
run(['python','research/kda_system/final_audit.py'],'final_artifact_audit.log')
run(['python','research/kda_system/package_artifact.py'],'final_package.log')
with tempfile.TemporaryDirectory(prefix='kda_models_verify_') as name:
    dest=Path(name)
    with tarfile.open(archive,'r:gz') as tar:
        for member in tar.getmembers():
            p=Path(member.name);assert not p.is_absolute() and '..' not in p.parts and member.isfile()
        tar.extractall(dest,filter='data')
    run(['python','research/kda_system/verify_package.py','--root',str(dest)],'final_package_verify.log')
print('MECHANISM MODELS FINALIZED',str(root/'paper/main.pdf'),'PDF hash',sha(root/'paper/main.pdf'),'archive',sha(archive),flush=True)
