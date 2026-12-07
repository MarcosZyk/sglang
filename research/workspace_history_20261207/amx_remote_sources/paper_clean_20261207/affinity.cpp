#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
extern "C" int bind_ordered(const int* cpus,int n) {
 int errors=0;
#pragma omp parallel num_threads(n) reduction(+:errors)
 {
  const int i=omp_get_thread_num();
  cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(cpus[i],&mask);
  errors+=sched_setaffinity(0,sizeof(mask),&mask)!=0;
 }
 return errors;
}
