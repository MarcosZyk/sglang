#include <torch/library.h>
#include <omp.h>
#include <sched.h>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <stdexcept>
namespace {
std::vector<int64_t> workers(int64_t n) {
  std::vector<int64_t> result(n * 2, -1);
#pragma omp parallel num_threads(n)
  {
    int tid = omp_get_thread_num();
    cpu_set_t mask; CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) std::terminate();
    result[2*tid] = sched_getcpu();
    result[2*tid+1] = CPU_COUNT(&mask);
  }
  return result;
}
std::vector<double> measure(int64_t full, int64_t team, int64_t tasks,
                           int64_t reps, int64_t mode) {
  TORCH_CHECK(full >= team && team > 0 && tasks > 0 && reps > 0);
  std::vector<int64_t> storage(std::max(full,tasks) * 16, 0);
  volatile int64_t *slot = storage.data();
  double elapsed = 0.;
  if (mode == 0) {
    double begin = omp_get_wtime();
#pragma omp parallel num_threads(team)
    {
      for (int64_t i=0;i<reps;++i) {
#pragma omp barrier
      }
    }
    elapsed = omp_get_wtime()-begin;
  } else {
    TORCH_CHECK(mode == 1 || mode == 2);
    for (int64_t j=0;j<reps;++j) {
      // Restore the full team outside the measured bracket, approximating
      // intervening model operators when mode=2. No arithmetic kernel is run.
      if (mode == 2) {
#pragma omp parallel num_threads(full)
        { slot[omp_get_thread_num()*16] += 1; }
      }
      double begin=omp_get_wtime();
#pragma omp parallel for schedule(static) num_threads(team)
      for (int64_t i=0;i<tasks;++i) slot[i*16] += 1;
      elapsed += omp_get_wtime()-begin;
    }
  }
  int64_t checksum=0;
  for (int64_t i=0;i<std::max(full,tasks);++i) checksum+=slot[i*16];
  return {elapsed*1.e6/reps, double(checksum)};
}
}
TORCH_LIBRARY(kda_runtime_diag_20261207, m) {
  m.def("workers(int team) -> int[]", &workers);
  m.def("measure(int full, int team, int tasks, int reps, int mode) -> float[]", &measure);
}
