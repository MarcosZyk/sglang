// Dedicated, persistent KDA executor. Include after global ScopedFTZ.
// Owns std::threads only: does not resize OpenMP teams or alter caller affinity.
// Explicit OMP_PLACES is the allocation authority; each selected CPU is verified
// by setting/getting the dedicated worker's own affinity before accepting jobs.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>
#include <sys/syscall.h>
#include <unistd.h>

namespace kda_caller_part_20261110 {
inline int64_t clock_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline bool& worker_context() { return kda_caller_math_20261110::executor_worker_context(); }
inline bool& caller_dispatching() { return kda_caller_math_20261110::executor_caller_dispatching(); }
struct DispatchScope {
  DispatchScope() {
    TORCH_CHECK(!worker_context() && !caller_dispatching(),
                "recursive dedicated KDA pool dispatch is unsupported");
    caller_dispatching() = true;
  }
  ~DispatchScope() { caller_dispatching() = false; }
};
inline std::mutex& dispatch_mutex() { return kda_caller_math_20261110::common_dispatch_mutex(); }
inline bool legal_workers(int workers) {
  return workers == 1 || workers == 4 || workers == 8 || workers == 16 ||
         workers == 32 || workers == 64;
}

// Supports explicit OpenMP resource intervals {cpu:count:stride} and place
// intervals {cpu-list}:count:stride. Abstract names and exclusions are rejected;
// no implicit expansion from the already-pinned master thread is performed.
class PlacesParser {
 public:
  explicit PlacesParser(const std::string& text) : text_(text) {}
  std::vector<int> parse() {
    std::vector<int> result;
    std::set<int> seen;
    whitespace();
    if (position_ == text_.size() || text_[position_] != '{') fail("explicit braces required");
    while (position_ < text_.size()) {
      expect('{');
      std::vector<int> base;
      for (;;) {
        const int64_t first = integer(false);
        int64_t count = 1, stride = 1;
        if (consume(':')) {
          count = integer(false);
          if (consume(':')) stride = integer(true);
        }
        interval_valid(count, stride);
        for (int64_t i = 0; i < count; ++i) base.push_back(cpu(first + i * stride));
        if (!consume(',')) break;
      }
      expect('}');
      int64_t repetitions = 1, place_stride = 1;
      if (consume(':')) {
        repetitions = integer(false);
        if (consume(':')) place_stride = integer(true);
      }
      interval_valid(repetitions, place_stride);
      for (int64_t i = 0; i < repetitions; ++i) {
        for (int b : base) {
          const int value = cpu(int64_t(b) + i * place_stride);
          if (seen.insert(value).second) result.push_back(value);
        }
      }
      whitespace();
      if (position_ == text_.size()) break;
      expect(',');
      whitespace();
      if (position_ == text_.size()) fail("trailing comma");
    }
    if (result.empty()) fail("empty allocation");
    return result;
  }
 private:
  const std::string& text_;
  size_t position_ = 0;
  [[noreturn]] void fail(const char* reason) const {
    throw std::invalid_argument(std::string("Invalid explicit OMP_PLACES at byte ") +
                                std::to_string(position_) + ": " + reason);
  }
  void whitespace() {
    while (position_ < text_.size() &&
           (text_[position_] == ' ' || text_[position_] == '\t' ||
            text_[position_] == '\n' || text_[position_] == '\r')) ++position_;
  }
  bool consume(char ch) {
    whitespace();
    if (position_ < text_.size() && text_[position_] == ch) { ++position_; return true; }
    return false;
  }
  void expect(char ch) { if (!consume(ch)) fail("unexpected token"); }
  int64_t integer(bool signed_value) {
    whitespace();
    int sign = 1;
    if (signed_value && position_ < text_.size() &&
        (text_[position_] == '-' || text_[position_] == '+')) {
      if (text_[position_] == '-') sign = -1;
      ++position_;
    }
    if (position_ == text_.size() || text_[position_] < '0' || text_[position_] > '9')
      fail("integer required");
    int64_t value = 0;
    while (position_ < text_.size() && text_[position_] >= '0' && text_[position_] <= '9') {
      value = value * 10 + (text_[position_] - '0');
      if (value > CPU_SETSIZE) fail("resource/interval exceeds supported CPU set");
      ++position_;
    }
    return sign * value;
  }
  void interval_valid(int64_t count, int64_t stride) {
    if (count < 1 || count > CPU_SETSIZE || stride == 0) fail("invalid interval");
  }
  int cpu(int64_t value) {
    if (value < 0 || value >= CPU_SETSIZE) fail("CPU outside supported CPU set");
    return static_cast<int>(value);
  }
};

inline std::string allocation_spec() {
  const char* places = std::getenv("OMP_PLACES");
  TORCH_CHECK(places && *places,
              "Dedicated KDA pool requires explicit allocated OMP_PLACES");
  return std::string(places);
}
inline std::vector<int> interleaved_cpus(const std::vector<int>& allocated) {
  // This project's physical domains are 0..39,40..79,80..119. Interleave
  // selected resources across these domains; other explicitly allocated IDs
  // remain legal but follow the known physical-core groups.
  std::array<std::vector<int>, 3> groups;
  std::vector<int> other;
  for (int cpu : allocated) {
    if (cpu < 120) groups[cpu / 40].push_back(cpu);
    else other.push_back(cpu);
  }
  for (auto& group : groups) std::sort(group.begin(), group.end());
  std::sort(other.begin(), other.end());
  std::vector<int> result;
  for (size_t i = 0;; ++i) {
    bool inserted = false;
    for (const auto& group : groups) {
      if (i < group.size()) { result.push_back(group[i]); inserted = true; }
    }
    if (!inserted) break;
  }
  result.insert(result.end(), other.begin(), other.end());
  return result;
}
inline void pin_and_validate(int cpu) {
  cpu_set_t target, actual;
  CPU_ZERO(&target); CPU_SET(cpu, &target);
  int error = pthread_setaffinity_np(pthread_self(), sizeof(target), &target);
  if (error) throw std::system_error(error, std::generic_category(),
                                     "pin dedicated KDA worker to CPU " + std::to_string(cpu));
  CPU_ZERO(&actual);
  error = pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual);
  if (error) throw std::system_error(error, std::generic_category(),
                                     "read dedicated KDA worker affinity");
  if (CPU_COUNT(&actual) != 1 || !CPU_ISSET(cpu, &actual) || sched_getcpu() != cpu)
    throw std::runtime_error("Dedicated KDA worker affinity validation failed for CPU " +
                             std::to_string(cpu));
}

class WorkerPool {
 public:
  explicit WorkerPool(std::vector<int> cpus)
      : cpus_(std::move(cpus)), workers_(static_cast<int>(cpus_.size())) {
    const int64_t start = clock_ns();
    threads_.reserve(workers_ - 1);
    try {
      for (int i = 1; i < workers_; ++i) threads_.emplace_back([this, i] { worker_loop(i); });
      std::unique_lock<std::mutex> lock(mutex_);
      ready_cv_.wait(lock, [&] { return ready_ == workers_ - 1; });
      const auto error = startup_error_;
      lock.unlock();
      if (error) std::rethrow_exception(error);
      setup_ns_ = clock_ns() - start;
    } catch (...) {
      stop_and_join();
      throw;
    }
  }
  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;
  ~WorkerPool() {
    std::lock_guard<std::mutex> caller_lock(call_mutex_);
    stop_and_join();
  }
  int64_t setup_ns() const { return setup_ns_; }
  const std::vector<int>& cpus() const { return cpus_; }

  void validate_caller() const {
    cpu_set_t actual;
    CPU_ZERO(&actual);
    const int error = pthread_getaffinity_np(pthread_self(), sizeof(actual), &actual);
    if (error) throw std::system_error(error, std::generic_category(),
                                      "read caller-participating KDA caller affinity");
    TORCH_CHECK(CPU_COUNT(&actual) == 1 && CPU_ISSET(cpus_[0], &actual) &&
                sched_getcpu() == cpus_[0],
                "caller participation requires unchanged singleton caller affinity on logical CPU0=",
                cpus_[0], "; caller is never rebound");
  }

  void run(int64_t tasks, const std::function<void(int64_t)>& function) {
    std::lock_guard<std::mutex> caller_lock(call_mutex_);
    // Eligibility is checked before publishing any callback/state write.
    validate_caller();
    std::function<void(int64_t)> owned_function = function;
    std::unique_lock<std::mutex> lock(mutex_);
    if (stopping_) throw std::runtime_error("Caller-participating KDA pool already stopped");
    function_ = std::move(owned_function);
    tasks_ = tasks;
    // Keep W logical completion acknowledgments: W-1 background workers plus
    // caller0. Only the executor role of logical worker0 changes.
    remaining_ = workers_;
    job_error_ = nullptr;
    cancelled_.store(false, std::memory_order_relaxed);
    ++generation_;
    work_cv_.notify_all();
    lock.unlock();

    std::exception_ptr caller_error;
    try {
      ::kda_caller_math_20261110::ScopedFTZ ftz;
      const int64_t quotient = tasks / workers_, remainder = tasks % workers_;
      const int64_t lo = 0, hi = quotient + (remainder > 0 ? 1 : 0);
      for (int64_t task = lo; task < hi; ++task) {
        if (cancelled_.load(std::memory_order_relaxed)) break;
        function_(task);
      }
    } catch (...) {
      caller_error = std::current_exception();
      cancelled_.store(true, std::memory_order_relaxed);
    }

    lock.lock();
    if (caller_error && !job_error_) job_error_ = caller_error;
    --remaining_;  // Caller acknowledges after its entire range/exception.
    if (remaining_ == 0) done_cv_.notify_one();
    // Every background worker must finish even if caller0 threw or cancelled.
    done_cv_.wait(lock, [&] { return remaining_ == 0; });
    const auto error = job_error_;
    function_ = {};
    lock.unlock();
    if (error) std::rethrow_exception(error);
  }

 private:
  std::vector<int> cpus_;
  const int workers_;
  std::vector<std::thread> threads_;
  std::mutex mutex_, call_mutex_;
  std::condition_variable work_cv_, done_cv_, ready_cv_;
  std::function<void(int64_t)> function_;
  std::exception_ptr startup_error_, job_error_;
  std::atomic<bool> cancelled_{false};
  uint64_t generation_ = 0;
  int64_t tasks_ = 0, setup_ns_ = 0;
  int ready_ = 0, remaining_ = 0;
  bool stopping_ = false;

  void stop_and_join() noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    work_cv_.notify_all();
    for (auto& thread : threads_) {
      if (thread.joinable()) thread.join();
    }
  }
  void worker_loop(int worker) noexcept {
    std::exception_ptr initialization_error;
    try { pin_and_validate(cpus_[worker]); }
    catch (...) { initialization_error = std::current_exception(); }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (initialization_error && !startup_error_) startup_error_ = initialization_error;
      ++ready_;
    }
    ready_cv_.notify_one();
    if (initialization_error) return;
    worker_context() = true;
    ::kda_caller_math_20261110::ScopedFTZ ftz;
    uint64_t seen_generation = 0;
    for (;;) {
      int64_t tasks;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        work_cv_.wait(lock, [&] { return stopping_ || generation_ != seen_generation; });
        if (stopping_) break;
        seen_generation = generation_;
        tasks = tasks_;
      }
      // Contiguous static ranges, including empty ranges when tasks < workers.
      // Quotient/remainder arithmetic avoids tasks*worker overflow.
      const int64_t quotient = tasks / workers_, remainder = tasks % workers_;
      const int64_t lo = int64_t(worker) * quotient + std::min<int64_t>(worker, remainder);
      const int64_t hi = lo + quotient + (worker < remainder ? 1 : 0);
      std::exception_ptr error;
      try {
        for (int64_t task = lo; task < hi; ++task) {
          if (cancelled_.load(std::memory_order_relaxed)) break;
          function_(task);
        }
      } catch (...) {
        error = std::current_exception();
        cancelled_.store(true, std::memory_order_relaxed);
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error && !job_error_) job_error_ = error;
        --remaining_;
        if (remaining_ == 0) done_cv_.notify_one();
      }
    }
    worker_context() = false;
  }
};

struct Registry {
  std::mutex mutex;
  std::map<int, std::unique_ptr<WorkerPool>> pools;
  std::string frozen_allocation;
  WorkerPool& get(int workers) {
    const std::string spec = allocation_spec();
    std::lock_guard<std::mutex> lock(mutex);
    TORCH_CHECK(pools.empty() || spec == frozen_allocation,
                "OMP_PLACES changed after dedicated KDA pool creation; use a fresh process");
    auto found = pools.find(workers);
    if (found != pools.end()) return *found->second;
    auto cpus = interleaved_cpus(PlacesParser(spec).parse());
    TORCH_CHECK(cpus.size() >= static_cast<size_t>(workers),
                "Allocated OMP_PLACES has fewer CPUs than requested KDA workers");
    cpus.resize(workers);
    auto pool = std::make_unique<WorkerPool>(std::move(cpus));
    auto* result = pool.get();
    if (pools.empty()) frozen_allocation = spec;
    pools.emplace(workers, std::move(pool));
    return *result;
  }
};
inline Registry& registry() { static Registry value; return value; }

inline void run_tasks(int workers, int64_t tasks,
                      const std::function<void(int64_t)>& function) {
  TORCH_CHECK(legal_workers(workers), "KDA pool workers must be 1,4,8,16,32,64");
  TORCH_CHECK(tasks >= 0 && (tasks == 0 || bool(function)),
              "KDA pool requires nonnegative tasks and a callable for live tasks");
  if (tasks == 0) return;
  DispatchScope context;
  std::lock_guard<std::mutex> serial(dispatch_mutex());
  if (workers == 1) {
    // The explicitly serial path does not create a worker or change the caller.
    ::kda_caller_math_20261110::ScopedFTZ ftz;
    for (int64_t task = 0; task < tasks; ++task) function(task);
  } else {
    registry().get(workers).run(tasks, function);
  }
}

// Columns: worker_id, requested_cpu, actual_cpu, affinity_count, Linux TID.
// Probes the actual pool workers through their normal dispatch mechanism.
// workers=1 describes the unchanged caller, with requested_cpu=-1.
inline at::Tensor mapping(int workers) {
  TORCH_CHECK(legal_workers(workers), "KDA pool workers must be 1,4,8,16,32,64");
  DispatchScope context;
  std::lock_guard<std::mutex> serial(dispatch_mutex());
  auto result = at::empty({workers, 5}, at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  auto* data = result.data_ptr<int64_t>();
  auto probe = [&](int64_t worker, int requested) {
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    const int error = pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity);
    if (error) throw std::system_error(error, std::generic_category(), "probe KDA pool affinity");
    const int actual = sched_getcpu(), count = CPU_COUNT(&affinity);
    if (requested >= 0 && (count != 1 || !CPU_ISSET(requested, &affinity) || actual != requested))
      throw std::runtime_error("Dedicated KDA pool affinity changed after initialization");
    auto* row = data + worker * 5;
    row[0] = worker; row[1] = requested; row[2] = actual; row[3] = count;
    row[4] = static_cast<int64_t>(syscall(SYS_gettid));
  };
  if (workers == 1) probe(0, -1);
  else {
    auto& pool = registry().get(workers);
    pool.run(workers, [&](int64_t worker) { probe(worker, pool.cpus()[worker]); });
  }
  return result;
}

// Records thread creation + constructor affinity-validation time. A caller's
// cold run includes parsing/registry setup as well; warm measurements must
// explicitly report/exclude first creation rather than silently amortize it.
inline int64_t setup_ns(int workers) {
  TORCH_CHECK(legal_workers(workers), "KDA pool workers must be 1,4,8,16,32,64");
  if (workers == 1) return 0;
  TORCH_CHECK(!worker_context(), "pool setup query from its own worker is unsupported");
  return registry().get(workers).setup_ns();
}
} // namespace kda_caller_part_20261110
