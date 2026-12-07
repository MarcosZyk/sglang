#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
extern "C" void probe(int *cpus, int *counts, int n) {
#pragma omp parallel num_threads(n)
 { int i=omp_get_thread_num(); cpu_set_t s; CPU_ZERO(&s); sched_getaffinity(0,sizeof(s),&s); cpus[i]=sched_getcpu(); counts[i]=CPU_COUNT(&s); }
}
