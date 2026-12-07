"""Validate startup binding and repair after actual OpenMP pool retirement."""
from pathlib import Path
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import subprocess
import sys

assert Path('/.dockerenv').exists()
ROOT=Path('/workspace');OUT=ROOT/'reports/servegen_evaluation/affinity_recovery_20261106'
p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args()
if args.worker is None:
    lock=(ROOT/'reports/servegen_evaluation/.pipeline.lock').open('a');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    for cores in [48,80,96]:
        subprocess.run(['taskset','-c','8-39,48-79,88-119',sys.executable,__file__,'--worker',str(cores)],cwd=ROOT,env={**os.environ,'LD_PRELOAD':''},check=True,timeout=45)
    rows=[json.loads((OUT/f'validation_c{cores}.json').read_text()) for cores in [48,80,96]]
    result=dict(complete=all(x['complete'] for x in rows),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),rows=rows,scope='Numerical/environment preflight only; no inference or benchmark latency result. Fresh process per core budget; actual OpenMP workers retired and regrown to exercise binding recovery.')
    (OUT/'recovery_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('AFFINITY RECOVERY VALIDATED', [r['cores'] for r in rows],flush=True)
    sys.exit(0)

sys.path.insert(0,str(ROOT/'research/kda_system'))
from balanced_affinity import cpus_for
cores=args.worker;cpus=cpus_for(cores);os.sched_setaffinity(0,cpus)
os.environ.update(OMP_NUM_THREADS=str(cores),MKL_NUM_THREADS=str(cores),SGLANG_CPU_OMP_THREADS_BIND=','.join(map(str,cpus)))
for key in ['OMP_PLACES','OMP_PROC_BIND','OMP_WAIT_POLICY']:os.environ.pop(key,None)
import ctypes
import torch
import sgl_kernel
sys.path.insert(0,str(ROOT/'research/kda_system/kimi_cpu_plugin_affinity_recovery'))
import kda_runtime as runtime

torch.ops.sgl_kernel.init_cpu_threads_env(','.join(map(str,cpus)))
initial_path=OUT/f'diagnostic_c{cores}_initial.json';os.environ['AMX_KIMI_AFFINITY_PATH']=str(initial_path)
runtime.check_serving_affinity();initial=json.loads(initial_path.read_text())
assert initial['complete'] and not initial['recovery_applied']
# A new pool inherits the bound main thread's singleton mask. Retiring the
# actual OpenMP workers reproduces the failure mechanism without fake probes.
libs=list((Path(torch.__file__).parent/'lib').glob('libgomp*'));assert len(libs)==1
lib=ctypes.CDLL(str(libs[0]));pause=lib.omp_pause_resource_all;pause.argtypes=[ctypes.c_int];pause.restype=ctypes.c_int
rc=pause(2);assert rc==0,rc
runtime._affinity_checked=False
repaired_path=OUT/f'diagnostic_c{cores}_repaired.json';os.environ['AMX_KIMI_AFFINITY_PATH']=str(repaired_path)
runtime.check_serving_affinity();repaired=json.loads(repaired_path.read_text())
assert repaired['complete'] and repaired['recovery_applied']
assert sorted(repaired['worker_cpus'])==sorted(cpus) and all(x==1 for x in repaired['worker_affinity_counts'])
assert repaired['before_recovery']['worker_cpus']!=repaired['worker_cpus']
result=dict(complete=True,cores=cores,initial=initial,repaired=repaired,retire_workers_return=rc,plugin_sha256=hashlib.sha256((ROOT/'research/kda_system/kimi_cpu_plugin_affinity_recovery/kda_runtime.py').read_bytes()).hexdigest())
(OUT/f'validation_c{cores}.json').write_text(json.dumps(result,indent=2)+'\n')
print('RECOVERY PASS',cores,'initial exact binding and repair after actual worker retirement',flush=True)
