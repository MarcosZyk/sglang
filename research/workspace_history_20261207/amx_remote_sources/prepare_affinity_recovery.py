"""Prepare isolated startup-affinity recovery; original kernels/plugins stay intact."""
from pathlib import Path
import datetime
import hashlib
import json

assert Path('/.dockerenv').exists()
ROOT = Path('/workspace')
CODE = ROOT / 'research/kda_system'
OUT = ROOT / 'reports/servegen_evaluation/affinity_recovery_20261106'
OUT.mkdir(exist_ok=False)
original_plugin = CODE / 'kimi_cpu_plugin'
plugin = CODE / 'kimi_cpu_plugin_affinity_recovery'
plugin.mkdir(exist_ok=False)
originals = [*original_plugin.glob('*.py'), CODE / 'servegen_a3b_launch.py', CODE / 'servegen_a3b_campaign.py',
             ROOT / '.cache/torch_extensions/kda_system/kda_system.so', ROOT / '.cache/torch_extensions/kda_optimality/kda_optimality.so',
             ROOT / 'reports/servegen_evaluation/a3b/plan.json']
hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in originals}
for p in original_plugin.glob('*.py'):
    (plugin / p.name).write_bytes(p.read_bytes())

runtime_path = plugin / 'kda_runtime.py'
text = runtime_path.read_text()
start = text.index('def check_serving_affinity():')
end = text.index('\n\ndef execute(', start)
replacement = '''def check_serving_affinity():
 global _affinity_checked
 path=os.environ.get('AMX_KIMI_AFFINITY_PATH')
 if not path or _affinity_checked:return
 import ctypes
 requested=[int(c) for c in os.environ['SGLANG_CPU_OMP_THREADS_BIND'].split(',')]
 assert len(set(requested))==len(requested)
 n=len(requested)
 lib=ctypes.CDLL('/workspace/.cache/affinity_probe/probe.so')
 def probe():
  cpus=(ctypes.c_int*n)();counts=(ctypes.c_int*n)();lib.probe(cpus,counts,ctypes.c_int(n))
  return dict(worker_cpus=list(cpus),worker_affinity_counts=list(counts),torch_threads=torch.get_num_threads())
 def valid(r):return sorted(r['worker_cpus'])==sorted(requested) and all(c==1 for c in r['worker_affinity_counts']) and r['torch_threads']==n
 before=probe();recovery=not valid(before)
 if recovery:
  # Model loading can change the worker pool. Re-establish the same requested
  # binding before warmup/KDA timing, then enforce the original exact check.
  os.sched_setaffinity(0,requested)
  torch.set_num_threads(n)
  torch.ops.sgl_kernel.init_cpu_threads_env(','.join(map(str,requested)))
 after=probe() if recovery else before
 accepted=valid(after)
 receipt=dict(complete=accepted,pid=os.getpid(),requested=requested,**after,
              recovery_applied=recovery,before_recovery=before,
              scope='One-time in-scheduler binding enforcement before KDA execution; warmup excluded from request timings. Pre-recovery diagnostics retained; exact core/count validation remains mandatory.')
 target=Path(path);temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(receipt,indent=2)+'\\n');temporary.replace(target)
 if not accepted:raise RuntimeError('In-scheduler OpenMP affinity rejected after recovery: '+str(receipt))
 _affinity_checked=True
'''
text = text[:start] + replacement + text[end:]
runtime_path.write_text(text)
launch = (CODE / 'servegen_a3b_launch.py').read_text()
assert launch.count("CODE/'kimi_cpu_plugin'") == 2
launch = launch.replace("CODE/'kimi_cpu_plugin'", "CODE/'kimi_cpu_plugin_affinity_recovery'")
launch = launch.replace("record=dict(complete=False,scope=", "record=dict(complete=False,affinity_recovery='Exact startup binding enforced before warmup; original KDA arithmetic preserved',scope=", 1)
(CODE / 'servegen_a3b_affinity_recovery_launch.py').write_text(launch)
campaign = (CODE / 'servegen_a3b_campaign.py').read_text()
campaign = campaign.replace("CODE/'servegen_a3b_launch.py'", "CODE/'servegen_a3b_affinity_recovery_launch.py'")
campaign = campaign.replace("if not needed:print('VERIFIED COMPLETE',c,r,v,flush=True);continue", "if not needed:\n       existing=done(c,r,v,stages[0]);state['configs'].append(dict(cores=c,rep=r,variant=v,tag=existing.name.removesuffix('_'+stages[0]+'.json'),stages=stages,reused=True));save();print('VERIFIED COMPLETE',c,r,v,flush=True);continue")
(CODE / 'servegen_a3b_affinity_recovery_campaign.py').write_text(campaign)
for p in [*plugin.glob('*.py'), CODE / 'servegen_a3b_affinity_recovery_launch.py', CODE / 'servegen_a3b_affinity_recovery_campaign.py']:
    compile(p.read_text(), str(p), 'exec')
for p in originals:
    assert hashes[str(p.relative_to(ROOT))] == hashlib.sha256(p.read_bytes()).hexdigest()
for name in ['campaign_status.json', 'coordinator_status.json', 'c48_r0_baseline_a0_scheduler_affinity.json']:
    (OUT / name).write_bytes((ROOT / 'reports/servegen_evaluation/a3b' / name).read_bytes())
receipt = dict(complete=True, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), original_sha256=hashes,
               recovery_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [*plugin.glob('*.py'), CODE / 'servegen_a3b_affinity_recovery_launch.py', CODE / 'servegen_a3b_affinity_recovery_campaign.py']},
               scope='Isolated recovery plugin/launcher/campaign; same CPU set and exact affinity validation; no original plugin, kernel, completed receipt or workload-plan changes. First failed attempt retained and excluded from effects.')
(OUT / 'recovery_build.json').write_text(json.dumps(receipt, indent=2)+'\n')
print('Isolated startup-affinity recovery prepared; original sources, kernels and plan hashes preserved.', flush=True)
