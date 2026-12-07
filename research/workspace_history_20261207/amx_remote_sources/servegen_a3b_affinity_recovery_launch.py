"""Pinned complete-model benchmark launcher; distinct from the preserved service."""
from pathlib import Path
import argparse, hashlib, importlib.util, json, os, signal, subprocess, sys, time
assert Path('/.dockerenv').exists()
ROOT=Path('/workspace'); CODE=ROOT/'research/kda_system'; OUT=ROOT/'reports/servegen_evaluation/a3b'; OUT.mkdir(parents=True,exist_ok=True)
p=argparse.ArgumentParser();p.add_argument('--cores',type=int,required=True);p.add_argument('--variant',choices=['baseline','optimized'],required=True);p.add_argument('--tag',required=True);p.add_argument('--profile',action='store_true');p.add_argument('--omp-wait-policy',choices=['default','PASSIVE','ACTIVE'],default='default');a=p.parse_args()
assert a.tag.replace('_','').replace('-','').isalnum()
from balanced_affinity import configure,verify
cpus=configure(a.cores)
import torch
torch.set_num_threads(a.cores);torch.set_num_interop_threads(1)
affinity=verify(a.cores,cpus)
# The OpenMP probe binds the calling thread too. Restore its full intended
# mask before spawning SGLang; a singleton inherited mask makes libnuma
# reject the other CPUs in the explicit SGLang bind list.
os.sched_setaffinity(0,cpus)
assert set(os.sched_getaffinity(0))==set(cpus)
model=ROOT/'models/Kimi-Linear-48B-A3B-Instruct';old=ROOT/'reports/kimi_linear_e2e';receipt=json.loads((old/'model_receipt.json').read_text())
assert receipt['complete'] and receipt['revision']=='e1df551a447157d4658b573f9a695d57658590e9'
for name,z in receipt['files'].items():assert (model/name).stat().st_size==z['size']
for name in ['conv_validation.json','kda_runtime_validation.json','dummy_http_smoke.json']:assert json.loads((old/name).read_text())['complete']
config=json.loads((model/'config.json').read_text());assert config['num_hidden_layers']==27 and config['num_experts']==256 and len(config['linear_attn_config']['kda_layers'])==20
spec=importlib.util.find_spec('sglang');sgroot=Path(spec.origin).parent
sources=['__init__.py','srt/models/kimi_linear.py','srt/layers/attention/intel_amx_backend.py','srt/managers/scheduler.py','srt/entrypoints/http_server.py']
source_hashes={n:hashlib.sha256((sgroot/n).read_bytes()).hexdigest() for n in sources if (sgroot/n).exists()}
env=os.environ.copy();env.update(LD_PRELOAD='',PYTHONPATH=str(CODE/'kimi_cpu_plugin_affinity_recovery'),AMX_KIMI_CPU_PLUGIN='1',AMX_KIMI_KDA_VARIANT=a.variant,SGLANG_CPU_OMP_THREADS_BIND=','.join(map(str,cpus)),OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
# SGLang applies its explicit CPU bind list; inherited OMP_PLACES is interpreted
# inconsistently by spawned helper interpreters under a narrowed affinity mask.
# Verify the actual scheduler pool separately before accepting any timing.
env.pop('OMP_PLACES',None);env.pop('OMP_PROC_BIND',None)
# Keep SGLang's ordinary runtime wait policy for research comparisons. PASSIVE
# is an explicit diagnostic option, not inherited from the launcher probe.
env.pop('OMP_WAIT_POLICY',None)
if a.omp_wait_policy!='default':env['OMP_WAIT_POLICY']=a.omp_wait_policy
env['AMX_KIMI_AFFINITY_PATH']=str(OUT/(a.tag+'_scheduler_affinity.json'))
env.pop('AMX_KIMI_CAPTURE_PATH',None);env.pop('AMX_KIMI_PROFILE_PATH',None)
if a.profile:env['AMX_KIMI_PROFILE_PATH']=str(OUT/(a.tag+'_core_profile.jsonl'))
command=[sys.executable,'-m','sglang.launch_server','--model-path',str(model),'--served-model-name','kimi-linear-48b-a3b','--device','cpu','--attention-backend','intel_amx','--dtype','bfloat16','--tp','1','--random-seed','20261108','--disable-overlap-schedule','--cuda-graph-backend-decode','disabled','--cuda-graph-backend-prefill','disabled','--disable-radix-cache','--mamba-radix-cache-strategy','no_buffer','--context-length','262144','--chunked-prefill-size','4096','--max-prefill-tokens','4096','--max-total-tokens','266240','--max-running-requests','8','--mem-fraction-static','0.85','--watchdog-timeout','1800','--trust-remote-code','--host','0.0.0.0','--port','30000']
record=dict(complete=False,affinity_recovery='Exact startup binding enforced before warmup; original KDA arithmetic preserved',scope='Full trained text-only model, 27 layers and all 256 experts; only KDA core variant changes',tag=a.tag,variant=a.variant,cores=a.cores,command=command,affinity=affinity,model_revision=receipt['revision'],model_receipt_sha256=hashlib.sha256((old/'model_receipt.json').read_bytes()).hexdigest(),weight_bytes=receipt['weight_bytes'],sglang_source_path=str(sgroot),sglang_source_sha256=source_hashes,torch_version=torch.__version__,plugin_sha256={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in (CODE/'kimi_cpu_plugin_affinity_recovery').glob('*.py')},kernel_library_sha256={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [ROOT/'.cache/torch_extensions/kda_system/kda_system.so',ROOT/'.cache/torch_extensions/kda_optimality/kda_optimality.so']},environment={k:v for k,v in env.items() if k.startswith(('AMX_KIMI','OMP_','MKL_','SGLANG_CPU')) or k in ['LD_PRELOAD','PYTHONPATH','OPENBLAS_NUM_THREADS']},script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),profiling_enabled=a.profile)
path=OUT/(a.tag+'_launch.json');assert not path.exists(),'Use a fresh tag; launch receipts must not be overwritten'
def save():path.write_text(json.dumps(record,indent=2)+'\n')
save()
with (OUT/(a.tag+'_server.log')).open('w') as log:
 child=subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 record['pid']=child.pid;record['launcher_pid']=os.getpid();record['started_unix']=time.time();save()
 def stop(signum,frame):
  if child.poll() is None:
   try:os.killpg(child.pid,signal.SIGTERM)
   except ProcessLookupError:pass
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 rc=child.wait();record['exit_code']=rc;record['finished_unix']=time.time();save()
print('SERVER EXIT',a.tag,rc,flush=True)
sys.exit(rc if rc>=0 else 128-rc)
