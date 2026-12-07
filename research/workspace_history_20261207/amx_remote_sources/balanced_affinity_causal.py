"""One SMT thread/core; domains are user supplied, not OS NUMA nodes."""
from pathlib import Path
import os, json, ctypes, subprocess
ROOT=Path('/workspace')
DOMAINS=[list(range(8,40)),list(range(48,80)),list(range(88,120))]
def cpus_for(cores):
 assert cores in [32,48,64,80,96]
 return [DOMAINS[i%3][i//3] for i in range(cores)]
def configure(cores):
 assert Path('/.dockerenv').exists()
 cpus=cpus_for(cores); assert set(cpus)<=os.sched_getaffinity(0)
 os.sched_setaffinity(0,cpus)
 os.environ.update(OMP_NUM_THREADS=str(cores),MKL_NUM_THREADS=str(cores),OMP_PLACES=','.join('{'+str(c)+'}' for c in cpus),OMP_PROC_BIND='true',OMP_WAIT_POLICY='PASSIVE')
 return cpus
SOURCE='''#define _GNU_SOURCE\n#include <omp.h>\n#include <sched.h>\nextern "C" void probe(int *cpus, int *counts, int n) {\n#pragma omp parallel num_threads(n)\n { int i=omp_get_thread_num(); cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(0,sizeof(s),&s); cpus[i]=sched_getcpu(); counts[i]=CPU_COUNT(&s); }\n}\n'''
def build_probe():
 import torch
 dest=ROOT/'.cache/affinity_probe'; dest.mkdir(exist_ok=True)
 src=dest/'probe.cpp';src.write_text(SOURCE)
 libs=list((Path(torch.__file__).parent/'lib').glob('libgomp*')); assert len(libs)==1,libs
 subprocess.run(['g++','-shared','-fPIC','-O2','-fopenmp',str(src),str(libs[0]),'-Wl,-rpath,'+str(libs[0].parent),'-o',str(dest/'probe.so')],check=True)
def verify(cores,requested):
 lib=ctypes.CDLL(str(ROOT/'.cache/affinity_probe/probe.so'))
 a=(ctypes.c_int*cores)();b=(ctypes.c_int*cores)();lib.probe(a,b,ctypes.c_int(cores))
 assert sorted(a)==sorted(requested) and all(v==1 for v in b),(list(a),list(b),requested)
 return {'requested_order':requested,'worker_cpus':list(a),'worker_affinity_counts':list(b),'domain_counts':[sum(c in domain for c in a) for domain in DOMAINS], 'physical_domain_basis':'User supplied 0-39/40-79/80-119; one logical OS NUMA node','omp_proc_bind':os.environ['OMP_PROC_BIND'],'omp_places':os.environ['OMP_PLACES'],'omp_wait_policy':os.environ.get('OMP_WAIT_POLICY','runtime_default')}
if __name__=='__main__':build_probe()
