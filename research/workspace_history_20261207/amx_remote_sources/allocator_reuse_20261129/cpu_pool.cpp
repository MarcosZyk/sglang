// Bounded CPU activation allocator for SGLang serving experiments.
// Registered at process initialization; caching is enabled only after model load.
#include <torch/extension.h>
#include <ATen/Parallel.h>
#include <c10/core/Allocator.h>
#include <c10/core/impl/alloc_cpu.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {
class Pool final : public c10::Allocator {
 public:
  Pool(c10::Allocator* upstream, size_t min_bytes, size_t max_cached_bytes)
      : upstream_(upstream), upstream_raw_(upstream->raw_deleter()),
        min_bytes_(min_bytes), max_cached_bytes_(max_cached_bytes) {}

  c10::DataPtr allocate(size_t n) override {
    if (!enabled_.load(std::memory_order_acquire) || n < min_bytes_) {
      return upstream_->allocate(n);
    }
    void* ptr = nullptr;
    size_t capacity = n;
    {
      std::lock_guard<std::mutex> guard(mu_);
      ++requests_by_size_[n];
      auto it = available_.lower_bound(n);
      if (it != available_.end() && it->first <= n * 2 &&
          !it->second.empty()) {
        capacity = it->first;
        ptr = it->second.back();
        it->second.pop_back();
        if (it->second.empty()) available_.erase(it);
        cached_bytes_ -= capacity;
        ++hits_;
      }
    }
    if (ptr == nullptr) {
      ptr = c10::alloc_cpu(n);
      TORCH_CHECK(ptr != nullptr, "CPU pool allocation failed");
      std::lock_guard<std::mutex> guard(mu_);
      ++misses_;
      ++misses_by_size_[n];
      total_upstream_bytes_ += n;
    }
    {
      std::lock_guard<std::mutex> guard(mu_);
      auto inserted = live_.emplace(ptr, capacity);
      TORCH_CHECK(inserted.second, "CPU pool pointer collision");
      live_bytes_ += capacity;
      auto& live_count = live_by_capacity_[capacity];
      ++live_count;
      peak_live_by_capacity_[capacity] = std::max(
          peak_live_by_capacity_[capacity], live_count);
      peak_live_bytes_ = std::max(peak_live_bytes_, live_bytes_);
    }
    return c10::DataPtr(ptr, ptr, &Pool::release_static,
                        c10::Device(c10::DeviceType::CPU));
  }

  c10::DeleterFnPtr raw_deleter() const override {
    return &Pool::release_static;
  }

  bool is_simple_data_ptr(const c10::DataPtr& p) const override {
    return p.get() == p.get_context();
  }

  void copy_data(void* dst, const void* src, size_t n) const override {
    std::memcpy(dst, src, n);
  }

  void activate() { enabled_.store(true, std::memory_order_release); }
  void deactivate() { enabled_.store(false, std::memory_order_release); }

  int64_t reserve(size_t n, int64_t count) {
    TORCH_CHECK(n >= min_bytes_ && count >= 0, "Invalid CPU pool reserve");
    int64_t added = 0;
    for (;;) {
      {
        std::lock_guard<std::mutex> guard(mu_);
        auto it = available_.find(n);
        const int64_t have = it == available_.end() ? 0 : it->second.size();
        if (have >= count) break;
        TORCH_CHECK(cached_bytes_ + n <= max_cached_bytes_,
                    "CPU pool reserve exceeds bounded cache budget");
      }
      void* ptr = c10::alloc_cpu(n);
      TORCH_CHECK(ptr != nullptr, "CPU pool reserve allocation failed");
      const int64_t bytes = static_cast<int64_t>(n);
      at::parallel_for(0, bytes, 1 << 20, [&](int64_t begin, int64_t end) {
        std::memset(static_cast<char*>(ptr) + begin, 0, end - begin);
      });
      {
        std::lock_guard<std::mutex> guard(mu_);
        available_[n].push_back(ptr);
        cached_bytes_ += n;
        peak_cached_bytes_ = std::max(peak_cached_bytes_, cached_bytes_);
        ++reserved_blocks_;
        total_upstream_bytes_ += n;
      }
      added += n;
    }
    return added;
  }

  pybind11::dict stats() const {
    std::lock_guard<std::mutex> guard(mu_);
    pybind11::dict out;
    out["enabled"] = enabled_.load(std::memory_order_acquire);
    out["cached_bytes"] = cached_bytes_;
    out["peak_cached_bytes"] = peak_cached_bytes_;
    out["live_bytes"] = live_bytes_;
    out["peak_live_bytes"] = peak_live_bytes_;
    out["hits"] = hits_;
    out["misses"] = misses_;
    out["reserved_blocks"] = reserved_blocks_;
    out["total_upstream_bytes"] = total_upstream_bytes_;
    out["max_cached_bytes"] = max_cached_bytes_;
    out["min_bytes"] = min_bytes_;
    out["classes"] = available_.size();
    pybind11::dict requests, misses, peak_live;
    for (const auto& [size, count] : requests_by_size_)
      requests[pybind11::int_(size)] = count;
    for (const auto& [size, count] : misses_by_size_)
      misses[pybind11::int_(size)] = count;
    for (const auto& [size, count] : peak_live_by_capacity_)
      peak_live[pybind11::int_(size)] = count;
    out["requests_by_size"] = requests;
    out["misses_by_size"] = misses;
    out["peak_live_by_capacity"] = peak_live;
    return out;
  }

  static void release_static(void* ptr);

 private:
  void release(void* ptr) {
    if (ptr == nullptr) return;
    size_t capacity = 0;
    bool retain = false;
    {
      std::lock_guard<std::mutex> guard(mu_);
      auto it = live_.find(ptr);
      if (it == live_.end()) {
        if (upstream_raw_) {
          upstream_raw_(ptr);
        } else {
          c10::free_cpu(ptr);
        }
        return;
      }
      capacity = it->second;
      live_.erase(it);
      live_bytes_ -= capacity;
      auto lit = live_by_capacity_.find(capacity);
      TORCH_INTERNAL_ASSERT(lit != live_by_capacity_.end() && lit->second > 0);
      if (--lit->second == 0) live_by_capacity_.erase(lit);
      retain = capacity <= max_cached_bytes_ - cached_bytes_;
      if (retain) {
        available_[capacity].push_back(ptr);
        cached_bytes_ += capacity;
        peak_cached_bytes_ = std::max(peak_cached_bytes_, cached_bytes_);
      }
    }
    if (!retain) c10::free_cpu(ptr);
  }

  c10::Allocator* upstream_;
  c10::DeleterFnPtr upstream_raw_;
  size_t min_bytes_, max_cached_bytes_;
  std::atomic<bool> enabled_{false};
  mutable std::mutex mu_;
  std::map<size_t, std::vector<void*>> available_;
  std::unordered_map<void*, size_t> live_;
  std::map<size_t, uint64_t> requests_by_size_, misses_by_size_;
  std::map<size_t, size_t> live_by_capacity_, peak_live_by_capacity_;
  size_t cached_bytes_ = 0, peak_cached_bytes_ = 0;
  size_t live_bytes_ = 0, peak_live_bytes_ = 0;
  uint64_t hits_ = 0, misses_ = 0, reserved_blocks_ = 0;
  uint64_t total_upstream_bytes_ = 0;
};
Pool* g_pool = nullptr;
std::mutex g_install_mu;
void Pool::release_static(void* ptr) {
  if (g_pool) g_pool->release(ptr);
  else c10::free_cpu(ptr);
}
Pool& require_pool() {
  TORCH_CHECK(g_pool != nullptr, "CPU pool is not installed");
  return *g_pool;
}
bool install(int64_t min_bytes, int64_t max_cached_bytes) {
  TORCH_CHECK(min_bytes > 0 && max_cached_bytes > min_bytes,
              "Invalid CPU pool limits");
  std::lock_guard<std::mutex> guard(g_install_mu);
  if (g_pool) return c10::GetAllocator(c10::DeviceType::CPU) == g_pool;
  auto* upstream = c10::GetAllocator(c10::DeviceType::CPU);
  TORCH_CHECK(upstream != nullptr, "Missing CPU allocator");
  auto* pool = new Pool(upstream, min_bytes, max_cached_bytes);
  g_pool = pool;
  c10::SetAllocator(c10::DeviceType::CPU, pool, 100);
  TORCH_CHECK(c10::GetAllocator(c10::DeviceType::CPU) == pool,
              "CPU pool registration was not selected");
  return true;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("install", &install);
  m.def("activate", [] { require_pool().activate(); });
  m.def("deactivate", [] { require_pool().deactivate(); });
  m.def("reserve", [](int64_t n, int64_t count) {
    return require_pool().reserve(n, count);
  });
  m.def("stats", [] { return require_pool().stats(); });
}
