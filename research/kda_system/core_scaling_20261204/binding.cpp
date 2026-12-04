#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <errno.h>
extern "C" void bind_workers(const int* requested,int* actual,int* counts,int* errors,int n) {
#pragma omp parallel num_threads(n)
 {
  int i=omp_get_thread_num();cpu_set_t s;CPU_ZERO(&s);CPU_SET(requested[i],&s);
  errors[i]=sched_setaffinity(0,sizeof(s),&s)==0?0:errno;
  CPU_ZERO(&s);sched_getaffinity(0,sizeof(s),&s);
  actual[i]=sched_getcpu();counts[i]=CPU_COUNT(&s);
 }
}
extern "C" void inspect_workers(int* actual,int* counts,int n) {
#pragma omp parallel num_threads(n)
 {
  int i=omp_get_thread_num();cpu_set_t s;CPU_ZERO(&s);sched_getaffinity(0,sizeof(s),&s);
  actual[i]=sched_getcpu();counts[i]=CPU_COUNT(&s);
 }
}
