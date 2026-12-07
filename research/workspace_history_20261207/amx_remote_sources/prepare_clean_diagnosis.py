"""Create isolated clean-environment campaigns; original receipts are immutable."""
from pathlib import Path
import json,hashlib,datetime
assert Path('/.dockerenv').exists()
R=Path('/workspace');S=R/'research/kda_system';O=R/'reports/kda_system/clean_diagnosis_20261109'
assert not O.exists();O.mkdir()
for name in ['model','kernel','thread']: (O/name).mkdir()
plugin=S/'kimi_cpu_plugin_clean_diagnosis';assert not plugin.exists();plugin.mkdir()
for f in (S/'kimi_cpu_plugin_causal_diagnosis').glob('*.py'):
 text=f.read_text().replace('diagnosis_model_runtime','diagnosis_model_runtime_clean')
 (plugin/f.name).write_text(text)
text=(S/'diagnosis_model_runtime.py').read_text()
text=text.replace('before=resource.getrusage(resource.RUSAGE_SELF);start=time.perf_counter_ns()',"before=resource.getrusage(resource.RUSAGE_SELF);sched0=[int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()];cpu0=time.thread_time_ns();start=time.perf_counter_ns()")
text=text.replace('end=time.perf_counter_ns();after=resource.getrusage(resource.RUSAGE_SELF)',"end=time.perf_counter_ns();cpu1=time.thread_time_ns();sched1=[int(x) for x in Path('/proc/thread-self/schedstat').read_text().split()];after=resource.getrusage(resource.RUSAGE_SELF)")
text=text.replace("record=context;record['model_forward_ns']=end-start","record=context;record['model_forward_ns']=end-start;record['caller_cpu_ns']=cpu1-cpu0;record['caller_schedstat_delta']=[b-a for a,b in zip(sched0,sched1)]")
text='from pathlib import Path\n'+text
(S/'diagnosis_model_runtime_clean.py').write_text(text)
text=(S/'causal_model_campaign.py').read_text().replace("O=R/'reports/kda_system/causal_diagnosis_20261109'","O=R/'reports/kda_system/clean_diagnosis_20261109/model'")
text=text.replace('causal_model_campaign.py','clean_model_campaign.py').replace('diagnosis_model_runtime.py','diagnosis_model_runtime_clean.py').replace('kimi_cpu_plugin_causal_diagnosis','kimi_cpu_plugin_clean_diagnosis')
text=text.replace("cases=[dict(name='L512_O32',input_ids=ids[:512],output_tokens=32),dict(name='L2048_O16',input_ids=ids[:2048],output_tokens=16)]","cases=[dict(name='L512_O32',input_ids=ids[:512],output_tokens=32),dict(name='L2048_O16',input_ids=ids[:2048],output_tokens=16),dict(name='L4096_O64',input_ids=ids[:4096],output_tokens=64)]")
text=text.replace('range(3)];rng.shuffle(blocks)','range(5)];rng.shuffle(blocks)').replace("labels[rep:]+labels[:rep]","labels[rep%3:]+labels[:rep%3]")
text=text.replace("seed=202611099,model_revision", "seed=202611099,clean_environment='Both conflicting project standby servers paused externally; restoration guaranteed by Docker orchestration EXIT trap. Same-loaded-model repeated crossover;5 temporal rounds per case.',model_revision")
text=text.replace("'/18'","'/45'")
(S/'clean_model_campaign.py').write_text(text)
for src,dst,subdir in [('causal_kernel_worker_v3.py','clean_kernel_worker.py','kernel'),('causal_kernel_campaign_v3.py','clean_kernel_campaign.py','kernel'),('causal_thread_worker.py','clean_thread_worker.py','thread')]:
 text=(S/src).read_text()
 text=text.replace('reports/kda_system/causal_diagnosis_20261109/kernel_retry_v3','reports/kda_system/clean_diagnosis_20261109/kernel')
 text=text.replace('reports/kda_system/causal_diagnosis_20261109/thread_cpu_probe','reports/kda_system/clean_diagnosis_20261109/thread')
 text=text.replace('causal_kernel_worker_v3.py','clean_kernel_worker.py')
 if dst=='clean_kernel_campaign.py':
  text=text.replace("cores=[32,64,96]","cores=[32,48,64,80,96]")
  text=text.replace("'/18'","'/30'")
  text=text.replace("scope='Causal diagnosis", "scope='Quiesced controls; both conflicting project standby services paused externally. Same unmodified binaries and source math. Causal diagnosis")
 (S/dst).write_text(text)
files=['research/kda_system/clean_thread_worker.py','research/kda_system/balanced_affinity_causal.py','research/kda_system/causal_thread_timing.cpp','.cache/torch_extensions/causal_thread_timing/causal_thread_timing.so','.cache/torch_extensions/kda_system/kda_system.so','.cache/torch_extensions/kda_optimality/kda_optimality.so','reports/kimi_linear_e2e/trained_text_layer0.pt','reports/kimi_linear_e2e/trained_text_layer0_t4096_b1.pt']
plan=dict(frozen_before_timing=True,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cores=[32,64,96],reps=[0,1,2],wait='PASSIVE',profile_pairs=12,seed=2026110909,hashes={f:hashlib.sha256((R/f).read_bytes()).hexdigest() for f in files},scope='Clean paired thread CPU/wall profiles using frozen prior binary; both overlapping standby services externally paused. Original A/A and observer controls. No phase sums across independent medians.')
(O/'thread/plan.json').write_text(json.dumps(plan,indent=2)+'\n')
text="""from pathlib import Path
import os,json,datetime,fcntl,subprocess,random,sys
assert Path('/.dockerenv').exists()
R=Path('/workspace');O=R/'reports/kda_system/clean_diagnosis_20261109/thread';plan=json.loads((O/'plan.json').read_text())
status=dict(complete=False,pid=os.getpid(),waiting_lock=True,finished=[])
def save():(O/'status.json').write_text(json.dumps(status,indent=2)+'\\n')
save()
try:
 with (R/'reports/servegen_evaluation/.pipeline.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);status['waiting_lock']=False;save()
  configs=[(c,r) for c in plan['cores'] for r in plan['reps']];random.Random(plan['seed']).shuffle(configs)
  for c,r in configs:
   status['active']=dict(cores=c,rep=r);save()
   with (O/f'c{c}_r{r}.log').open('w') as f:subprocess.run(['taskset','-c','0-119',sys.executable,str(R/'research/kda_system/clean_thread_worker.py'),'--cores',str(c),'--rep',str(r)],stdout=f,stderr=subprocess.STDOUT,check=True)
   status['finished'].append(status['active']);save();print('CLEAN THREAD PROCESS',len(status['finished']),'/9',flush=True)
 status['active']=None;status['complete']=True;status['finished_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();save()
except BaseException as e:status['error']=repr(e);save();raise
"""
(S/'clean_thread_campaign.py').write_text(text)
print('ISOLATED CAMPAIGNS CREATED',str(O))
