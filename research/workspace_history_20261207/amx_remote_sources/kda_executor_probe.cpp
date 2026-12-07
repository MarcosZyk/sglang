// Diagnostic executor probe only. No production KDA source is modified.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <immintrin.h>
#include <omp.h>
#include <sched.h>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <dirent.h>
#include <time.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// Same FTZ policy as the production flow, owned by this diagnostic translation unit.
struct ScopedFTZ {
  unsigned previous;
  ScopedFTZ() : previous(_mm_getcsr()) { _mm_setcsr(previous | 0x8040); }
  ~ScopedFTZ() { _mm_setcsr(previous); }
};

// Namespace isolation prevents the probe's inline static registry from being
// merged with an already-loaded primary kda_flow.so across ELF DSOs.
#define kda_flow_pool kda_executor_private_pool
#include "kda_flow_pool.inc"
#undef kda_flow_pool

namespace kda_executor_probe {
constexpr int64_t STATS_COLUMNS = 24;
inline int64_t wall_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline int64_t thread_cpu_ns() {
  timespec value;
  if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) != 0)
    throw std::runtime_error("executor probe thread CPU clock failed");
  return int64_t(value.tv_sec) * 1000000000LL + value.tv_nsec;
}
inline int64_t tid() { return static_cast<int64_t>(syscall(SYS_gettid)); }
inline int affinity_count() {
  cpu_set_t mask; CPU_ZERO(&mask);
  const int error = pthread_getaffinity_np(pthread_self(), sizeof(mask), &mask);
  if (error) throw std::system_error(error, std::generic_category(), "executor probe affinity");
  return CPU_COUNT(&mask);
}
struct Identity {
  std::vector<int64_t> tids;
  std::vector<int> cpus;
};
inline std::mutex& identity_mutex() { static std::mutex value; return value; }
inline std::map<int, Identity>& identities() { static std::map<int, Identity> value; return value; }
inline std::mutex& profile_mutex() { static std::mutex value; return value; }
inline std::atomic<uint64_t>& epochs() { static std::atomic<uint64_t> value{1}; return value; }

// Call explicitly before a timed/Torch-add sandwich. The first call creates the
// diagnostic-private pool; later executor_profile calls only copy cached IDs
// and do not submit a mapping job that would prematurely wake the pool.
inline at::Tensor prepare_pool(int64_t workers) {
  TORCH_CHECK(workers >= 1 && workers <= 64 &&
              kda_executor_private_pool::legal_workers(static_cast<int>(workers)),
              "probe workers must be 1,4,8,16,32,64");
  auto mapping = kda_executor_private_pool::mapping(static_cast<int>(workers));
  const auto* p = mapping.data_ptr<int64_t>();
  Identity identity;
  for (int64_t w = 0; w < workers; ++w) {
    identity.tids.push_back(p[w * 5 + 4]);
    identity.cpus.push_back(static_cast<int>(p[w * 5 + 2]));
  }
  std::lock_guard<std::mutex> lock(identity_mutex());
  identities()[static_cast<int>(workers)] = std::move(identity);
  return mapping;
}
inline Identity cached_identity(int workers, int64_t& fallback_ns) {
  {
    std::lock_guard<std::mutex> lock(identity_mutex());
    auto found = identities().find(workers);
    if (found != identities().end()) return found->second;
  }
  const int64_t start = wall_ns();
  prepare_pool(workers);
  fallback_ns = wall_ns() - start;
  std::lock_guard<std::mutex> lock(identity_mutex());
  return identities().at(workers);
}

struct alignas(64) Trace {
  int64_t tid = -1;
  int entry_cpu = -1, exit_cpu = -1, mask_count = -1, omp_team = -1;
  int64_t count = 0, first_task = -1, last_task = -1;
  int64_t entry_wall = 0, exit_wall = 0, entry_cpu_ns = 0, exit_cpu_ns = 0;
  int64_t callback_wall = 0, callback_cpu = 0;
};
struct WorkerIndexCache { uint64_t epoch = 0; int worker = -1; };
inline WorkerIndexCache& worker_index_cache() {
  static thread_local WorkerIndexCache value;
  return value;
}
inline int pool_worker_index(uint64_t epoch, const Identity& identity, int workers) {
  if (workers == 1) return 0;
  auto& local = worker_index_cache();
  if (local.epoch != epoch) {
    const int64_t current = tid();
    auto found = std::find(identity.tids.begin(), identity.tids.end(), current);
    if (found == identity.tids.end()) throw std::runtime_error("unknown probe pool worker TID");
    local.worker = static_cast<int>(found - identity.tids.begin());
    local.epoch = epoch;
  }
  return local.worker;
}

// Eight uint64 stores per task occupy an independent 64-byte cache line.
// The output is returned to Python, so these operations remain observable.
inline void marker(uint64_t* output, int64_t task) {
  uint64_t value = uint64_t(task) + 0x9e3779b97f4a7c15ULL;
  for (int r = 0; r < 8; ++r) {
    value ^= value >> 13;
    value *= 0xbf58476d1ce4e5b9ULL;
    value += uint64_t(r) + 0x94d049bb133111ebULL;
    output[task * 8 + r] = value;
  }
}

using Result = std::tuple<at::Tensor, at::Tensor>;
// kind0=profiled pool, kind1=profiled explicit OpenMP,
// kind2=unprofiled pool marker, kind3=unprofiled explicit OpenMP marker.
// The same callback type/capture is used in all four arms; kind2/3 suppress
// all callback clocks, identity lookup and per-worker trace writes.
inline Result executor_profile(int64_t workers_arg, int64_t tasks, int64_t kind) {
  const int64_t function_entry = wall_ns();
  TORCH_CHECK(workers_arg == 1 || workers_arg == 4 || workers_arg == 8 ||
              workers_arg == 16 || workers_arg == 32 || workers_arg == 64,
              "probe workers must be 1,4,8,16,32,64");
  TORCH_CHECK(tasks >= 0 && tasks <= 4096, "probe tasks must be 0..4096");
  TORCH_CHECK(kind >= 0 && kind <= 3, "probe kind must be 0..3");
  const int workers = static_cast<int>(workers_arg);
  const bool use_pool = (kind & 1) == 0, instrument = kind < 2;
  const int64_t validation_end = wall_ns();
  std::lock_guard<std::mutex> serial(profile_mutex());
  const int64_t allocation_begin = wall_ns();
  auto stats = at::empty({workers + 1, STATS_COLUMNS},
                         at::TensorOptions().device(at::kCPU).dtype(at::kDouble));
  auto markers = at::empty({tasks, 8},
                           at::TensorOptions().device(at::kCPU).dtype(at::kLong));
  auto* s = stats.data_ptr<double>();
  auto* output = reinterpret_cast<uint64_t*>(markers.data_ptr<int64_t>());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(output) % 64 == 0,
              "marker output must be 64-byte aligned");
  std::fill(s, s + (workers + 1) * STATS_COLUMNS, 0.);
  // Serial pre-touch before timing. Never use a Torch zero/add that might alter
  // the predecessor OpenMP team while allocating the diagnostic outputs.
  if (tasks) std::fill(output, output + tasks * 8, uint64_t(0));
  std::vector<Trace> trace(workers);
  const int64_t allocation_end = wall_ns();
  int64_t fallback_setup_ns = 0;
  Identity identity;
  if (use_pool && workers > 1) identity = cached_identity(workers, fallback_setup_ns);
  const uint64_t epoch = epochs().fetch_add(1, std::memory_order_relaxed);
  const int64_t caller_tid = tid();
  const int caller_cpu_before = sched_getcpu(), caller_mask_before = affinity_count();
  const int omp_max_before = omp_get_max_threads();

  auto callback = [&](int64_t task) {
    if (!instrument) { marker(output, task); return; }
    const int64_t entry_wall = wall_ns(), entry_cpu_clock = thread_cpu_ns();
    const int worker = use_pool ? pool_worker_index(epoch, identity, workers)
                               : omp_get_thread_num();
    if (worker < 0 || worker >= workers) throw std::runtime_error("invalid probe worker index");
    auto& row = trace[worker];
    if (row.count == 0) {
      row.tid = tid(); row.entry_cpu = sched_getcpu(); row.mask_count = affinity_count();
      row.omp_team = omp_get_num_threads(); row.first_task = task;
      row.entry_wall = entry_wall; row.entry_cpu_ns = entry_cpu_clock;
    }
    marker(output, task);
    const int64_t exit_cpu_clock = thread_cpu_ns(), exit_wall = wall_ns();
    row.callback_wall += exit_wall - entry_wall;
    row.callback_cpu += exit_cpu_clock - entry_cpu_clock;
    row.exit_wall = exit_wall; row.exit_cpu_ns = exit_cpu_clock;
    row.exit_cpu = sched_getcpu(); row.last_task = task; ++row.count;
  };

  // Allocation/validation/ID setup are outside the common dispatch boundary.
  // Pool std::function construction, registry lookup, wake/barrier and the
  // explicit OpenMP region all remain inside their respective dispatch wall.
  std::exception_ptr omp_error;
  std::mutex omp_error_mutex;
  const int64_t start = wall_ns();
  if (use_pool) {
    kda_executor_private_pool::run_tasks(workers, tasks,
                                       std::function<void(int64_t)>(callback));
  } else if (workers == 1) {
    ScopedFTZ ftz;
    for (int64_t task = 0; task < tasks; ++task) callback(task);
  } else {
#pragma omp parallel num_threads(workers)
    {
      ScopedFTZ ftz;
#pragma omp for schedule(static)
      for (int64_t task = 0; task < tasks; ++task) {
        try { callback(task); }
        catch (...) {
          std::lock_guard<std::mutex> lock(omp_error_mutex);
          if (!omp_error) omp_error = std::current_exception();
        }
      }
    }
  }
  const int64_t end = wall_ns();
  if (omp_error) std::rethrow_exception(omp_error);
  const int caller_cpu_after = sched_getcpu(), caller_mask_after = affinity_count();
  const int omp_max_after = omp_get_max_threads();
  int64_t sum_wall = 0, sum_cpu = 0, max_span = 0, callbacks = 0;
  for (int w = 0; w < workers; ++w) {
    const auto& row = trace[w]; auto* dst = s + (w + 1) * STATS_COLUMNS;
    dst[0] = w; dst[1] = row.tid; dst[2] = row.entry_cpu; dst[3] = row.exit_cpu;
    dst[4] = row.mask_count; dst[5] = row.count;
    if (row.count) {
      dst[6] = row.entry_wall - start; dst[7] = row.exit_wall - start;
      dst[8] = row.entry_cpu_ns; dst[9] = row.exit_cpu_ns;
      dst[10] = row.callback_wall; dst[11] = row.callback_cpu;
      dst[12] = row.exit_wall - row.entry_wall;
      dst[13] = row.exit_cpu_ns - row.entry_cpu_ns;
      max_span = std::max(max_span, row.exit_wall - row.entry_wall);
    }
    dst[14] = row.first_task; dst[15] = row.last_task; dst[16] = row.omp_team;
    dst[17] = (use_pool && workers > 1) ? identity.cpus[w] : -1;
    dst[18] = use_pool ? 1 : 0;
    sum_wall += row.callback_wall; sum_cpu += row.callback_cpu; callbacks += row.count;
  }
  uint64_t checksum = 0;
  for (int64_t i = 0; i < tasks * 8; ++i) checksum ^= output[i];
  s[0] = end - start; s[1] = sum_wall; s[2] = sum_cpu; s[3] = max_span;
  s[4] = workers; s[5] = tasks; s[6] = kind; s[7] = instrument ? 1 : 0;
  s[8] = validation_end - function_entry;
  s[9] = allocation_end - allocation_begin; s[10] = fallback_setup_ns;
  s[11] = start - function_entry; s[12] = caller_tid;
  s[13] = caller_cpu_before; s[14] = caller_cpu_after;
  s[15] = caller_mask_before; s[16] = caller_mask_after;
  s[17] = omp_max_before; s[18] = omp_max_after; s[19] = callbacks;
  s[20] = start; s[21] = uint32_t(checksum); s[22] = uint32_t(checksum >> 32);
  s[23] = wall_ns() - function_entry;
  return {stats, markers};
}

// Thread snapshots are separate diagnostics; do not insert directory scans into
// primary latency loops. No OpenMP region is entered by these two functions.
inline at::Tensor task_ids() {
  std::vector<int64_t> ids;
  DIR* directory = opendir("/proc/self/task");
  if (!directory) throw std::runtime_error("cannot list /proc/self/task");
  while (auto* entry = readdir(directory)) {
    const char* name = entry->d_name;
    if (name[0] < '0' || name[0] > '9') continue;
    char* end = nullptr; const long value = std::strtol(name, &end, 10);
    if (end && *end == '\0') ids.push_back(value);
  }
  closedir(directory); std::sort(ids.begin(), ids.end());
  auto result = at::empty({static_cast<int64_t>(ids.size())},
                          at::TensorOptions().device(at::kCPU).dtype(at::kLong));
  if (!ids.empty()) std::copy(ids.begin(), ids.end(), result.data_ptr<int64_t>());
  return result;
}
inline at::Tensor runtime_state() {
  auto result = at::empty({8}, at::TensorOptions().device(at::kCPU).dtype(at::kLong));
  auto* p = result.data_ptr<int64_t>();
  p[0] = omp_get_max_threads(); p[1] = omp_get_num_threads();
  p[2] = omp_get_dynamic(); p[3] = omp_get_thread_limit();
  p[4] = omp_get_thread_num(); p[5] = tid(); p[6] = sched_getcpu(); p[7] = affinity_count();
  return result;
}
// Controlled actual GOMP region identity probe. This enters an explicit team;
// use in a separate trace or only at a boundary already in the same team state.
inline at::Tensor omp_mapping(int64_t workers) {
  TORCH_CHECK(workers >= 1 && workers <= 96, "OMP mapping workers must be 1..96");
  auto result = at::empty({workers, 5},
                          at::TensorOptions().device(at::kCPU).dtype(at::kLong));
  auto* p = result.data_ptr<int64_t>();
#pragma omp parallel num_threads(workers)
  {
    const int w = omp_get_thread_num();
    p[w * 5] = w; p[w * 5 + 1] = tid(); p[w * 5 + 2] = sched_getcpu();
    p[w * 5 + 3] = affinity_count(); p[w * 5 + 4] = omp_get_num_threads();
  }
  return result;
}
} // namespace kda_executor_probe

TORCH_LIBRARY(kda_executor_probe, m) {
  m.def("prepare_pool(int workers) -> Tensor", kda_executor_probe::prepare_pool);
  m.def("executor_profile(int workers, int tasks, int kind) -> (Tensor, Tensor)",
        kda_executor_probe::executor_profile);
  m.def("task_ids() -> Tensor", kda_executor_probe::task_ids);
  m.def("runtime_state() -> Tensor", kda_executor_probe::runtime_state);
  m.def("omp_mapping(int workers) -> Tensor", kda_executor_probe::omp_mapping);
}
