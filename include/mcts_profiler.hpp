#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>

#if defined(MCTS_ENABLE_NVTX)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <nvtx3/nvToolsExt.h>
#define MCTS_NVTX_SCOPE(name) MCTSProfiler::NvtxScope MCTS_PROFILE_JOIN(mcts_nvtx_scope_, __LINE__)(name)
#else
#define MCTS_NVTX_SCOPE(name) ((void)0)
#endif

#define MCTS_PROFILE_JOIN_IMPL(left, right) left##right
#define MCTS_PROFILE_JOIN(left, right) MCTS_PROFILE_JOIN_IMPL(left, right)

#if defined(MCTS_ENABLE_NVTX)
namespace MCTSProfiler {
class NvtxScope {
public:
  explicit NvtxScope(const char *name) { nvtxRangePushA(name); }
  ~NvtxScope() { nvtxRangePop(); }
};
} // namespace MCTSProfiler
#endif

#if defined(MCTS_ENABLE_PROFILE)
namespace MCTSProfiler {

struct ThreadProfileStats {
  uint64_t select_ns = 0;
  uint64_t child_construct_ns = 0;
  uint64_t node_init_ns = 0;
  uint64_t eval_wait_ns = 0;
  uint64_t backpressure_wait_ns = 0;
  uint64_t buffer_swap_wait_ns = 0;
  uint64_t backup_ns = 0;
  uint64_t try_simulate_total_ns = 0;
  uint64_t slot_wait_ns = 0;
  uint64_t encoding_ns = 0;
  uint64_t total_descents = 0;
  uint64_t collisions = 0;
  uint64_t end_node_hits = 0;
  uint64_t nodes_allocated = 0;
  uint64_t metrics_cas_retries = 0;
  uint64_t metrics_cas_updates = 0;
  uint64_t backup_factors_cas_retries = 0;
  uint64_t backup_factors_cas_updates = 0;
  uint64_t slot_wait_count = 0;
  uint64_t simulations = 0;
};

struct BatchProfileStats {
  uint64_t batches = 0;
  uint64_t total_batch_size = 0;
  uint64_t min_batch_size = 0;
  uint64_t max_batch_size = 0;
  uint64_t batch_wait_ns = 0;
  uint64_t commit_wait_ns = 0;
  uint64_t launch_ns = 0;
  uint64_t gpu_sync_ns = 0;
  uint64_t inline_backup_ns = 0;
};

class BatchProfileAggregator {
public:
  static BatchProfileAggregator &instance() {
    static BatchProfileAggregator aggregator;
    return aggregator;
  }

  void reset() {
    std::lock_guard lock(mutex_);
    total_ = {};
    generation_.fetch_add(1, std::memory_order_release);
  }

  uint64_t generation() const { return generation_.load(std::memory_order_acquire); }

  void merge(const BatchProfileStats &stats) {
    std::lock_guard lock(mutex_);
    total_.batches += stats.batches;
    total_.total_batch_size += stats.total_batch_size;
    if (stats.batches != 0) {
      total_.min_batch_size = total_.batches == stats.batches
                                  ? stats.min_batch_size
                                  : std::min(total_.min_batch_size, stats.min_batch_size);
      total_.max_batch_size = std::max(total_.max_batch_size, stats.max_batch_size);
    }
    total_.batch_wait_ns += stats.batch_wait_ns;
    total_.commit_wait_ns += stats.commit_wait_ns;
    total_.launch_ns += stats.launch_ns;
    total_.gpu_sync_ns += stats.gpu_sync_ns;
    total_.inline_backup_ns += stats.inline_backup_ns;
  }

  void print() const {
    BatchProfileStats s;
    {
      std::lock_guard lock(mutex_);
      s = total_;
    }
    const uint64_t total_ns = s.batch_wait_ns + s.commit_wait_ns + s.launch_ns + s.gpu_sync_ns + s.inline_backup_ns;
    const double total_ms = static_cast<double>(total_ns) / 1.0e6;
    const auto row = [total_ms](const char *name, uint64_t ns) {
      const double ms = static_cast<double>(ns) / 1.0e6;
      const double pct = total_ms > 0.0 ? 100.0 * ms / total_ms : 0.0;
      std::cout << std::left << std::setw(28) << name << std::right << std::setw(12) << std::fixed
                << std::setprecision(3) << ms << " ms" << std::setw(9) << std::setprecision(2) << pct << "%\n";
    };

    std::cout << "\n=== Inference & triple-buffer pipeline ===\n"
              << "Batches flushed: " << s.batches << "\n"
              << "Average batch size: " << std::fixed << std::setprecision(2)
              << (s.batches ? static_cast<double>(s.total_batch_size) / static_cast<double>(s.batches) : 0.0) << "\n"
              << "Min/max batch size: " << s.min_batch_size << "/" << s.max_batch_size << "\n"
              << "Inference thread time breakdown:\n";
    row("batch fill wait", s.batch_wait_ns);
    row("two-phase commit wait", s.commit_wait_ns);
    row("async GPU launch", s.launch_ns);
    row("cudaEventSynchronize", s.gpu_sync_ns);
    row("inline backup callbacks", s.inline_backup_ns);
  }

private:
  mutable std::mutex mutex_;
  std::atomic<uint64_t> generation_{0};
  BatchProfileStats total_;
};

struct BatchThreadLocal {
  BatchProfileStats stats;
  uint64_t generation = 0;
};

inline BatchThreadLocal &batch_thread_local() {
  thread_local BatchThreadLocal local;
  return local;
}

inline BatchProfileStats &sync_batch_generation() {
  auto &local = batch_thread_local();
  const uint64_t generation = BatchProfileAggregator::instance().generation();
  if (local.generation != generation) {
    local.stats = {};
    local.generation = generation;
  }
  return local.stats;
}

inline void reset_batch_thread_stats() {
  auto &local = batch_thread_local();
  local.stats = {};
  local.generation = BatchProfileAggregator::instance().generation();
}

inline void record_batch_size(uint64_t batch_size) {
  auto &stats = sync_batch_generation();
  ++stats.batches;
  stats.total_batch_size += batch_size;
  if (stats.batches == 1) {
    stats.min_batch_size = batch_size;
    stats.max_batch_size = batch_size;
  } else {
    stats.min_batch_size = std::min(stats.min_batch_size, batch_size);
    stats.max_batch_size = std::max(stats.max_batch_size, batch_size);
  }
}

inline void merge_batch_thread_stats() {
  auto &stats = sync_batch_generation();
  BatchProfileAggregator::instance().merge(stats);
  stats = {};
}

inline ThreadProfileStats &thread_stats() {
  thread_local ThreadProfileStats stats;
  return stats;
}

class ScopeTimer {
public:
  explicit ScopeTimer(uint64_t &destination) : destination_(destination), start_(Clock::now()) {}
  ~ScopeTimer() {
    destination_ += static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count());
  }

private:
  using Clock = std::chrono::steady_clock;
  uint64_t &destination_;
  Clock::time_point start_;
};

class ProfileAggregator {
public:
  static ProfileAggregator &instance() {
    static ProfileAggregator aggregator;
    return aggregator;
  }

  void reset() {
    std::lock_guard lock(mutex_);
    total_ = {};
    wall_start_ = std::chrono::steady_clock::now();
    BatchProfileAggregator::instance().reset();
  }

  void merge(const ThreadProfileStats &stats) {
    std::lock_guard lock(mutex_);
    add(total_, stats);
  }

  void print(uint64_t completed_simulations) const {
    ThreadProfileStats stats;
    std::chrono::steady_clock::time_point wall_start;
    {
      std::lock_guard lock(mutex_);
      stats = total_;
      wall_start = wall_start_;
    }

    const double wall_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - wall_start)
                               .count();
    const double thread_ms = static_cast<double>(stats.try_simulate_total_ns) / 1.0e6;
    const uint64_t child_construct_exclusive_ns =
        stats.child_construct_ns > stats.node_init_ns ? stats.child_construct_ns - stats.node_init_ns : 0;
    const uint64_t eval_sub_ns = stats.encoding_ns + stats.buffer_swap_wait_ns;
    const uint64_t eval_dispatch_overhead_ns =
        stats.eval_wait_ns > eval_sub_ns ? stats.eval_wait_ns - eval_sub_ns : 0;
    const uint64_t measured_stage_ns = stats.select_ns + child_construct_exclusive_ns + stats.node_init_ns +
                                       stats.eval_wait_ns + stats.backup_ns;
    const uint64_t overhead_ns = stats.try_simulate_total_ns > measured_stage_ns
                                     ? stats.try_simulate_total_ns - measured_stage_ns
                                     : 0;
    const auto row = [thread_ms](const char *name, uint64_t ns) {
      const double ms = static_cast<double>(ns) / 1.0e6;
      const double percent = thread_ms > 0.0 ? 100.0 * ms / thread_ms : 0.0;
      std::cout << std::left << std::setw(28) << name << std::right << std::setw(12) << std::fixed
                << std::setprecision(3) << ms << " ms" << std::setw(9) << std::setprecision(2) << percent << "%\n";
    };

    std::cout << "\n=== MCTS profiling ===\n"
              << "Wall time: " << std::fixed << std::setprecision(3) << wall_ms << " ms\n"
              << "Completed simulations: " << completed_simulations << "\n"
              << "Throughput: "
              << (wall_ms > 0.0 ? 1000.0 * static_cast<double>(completed_simulations) / wall_ms : 0.0)
              << " simulations/sec\n"
              << "Exclusive worker search time breakdown (try_simulate total: " << thread_ms << " ms):\n";
    row("select_child", stats.select_ns);
    row("child construction", child_construct_exclusive_ns);
    row("node initialization", stats.node_init_ns);
    row("buffer swap wait", stats.buffer_swap_wait_ns);
    row("input encoding", stats.encoding_ns);
    row("dispatch overhead", eval_dispatch_overhead_ns);
    row("end-node backup", stats.backup_ns);
    row("unattributed / overhead", overhead_ns);

    const double retry_updates =
        static_cast<double>(stats.metrics_cas_updates + stats.backup_factors_cas_updates);
    std::cout << "Pre-descent backpressure wait: " << static_cast<double>(stats.backpressure_wait_ns) / 1.0e6
              << " ms\n"
              << "Descents: " << stats.total_descents << "\n"
              << "EXPANDING collisions: " << stats.collisions << " ("
              << (stats.total_descents ? 100.0 * static_cast<double>(stats.collisions) /
                                             static_cast<double>(stats.total_descents)
                                       : 0.0)
              << "%)\n"
              << "Average CAS retries/update: "
              << (retry_updates > 0.0
                      ? static_cast<double>(stats.metrics_cas_retries + stats.backup_factors_cas_retries) /
                            retry_updates
                      : 0.0)
              << "\n"
              << "Nodes allocated/simulation: "
              << (completed_simulations
                      ? static_cast<double>(stats.nodes_allocated) / static_cast<double>(completed_simulations)
                      : 0.0)
              << "\n"
              << "Slot waits: " << stats.slot_wait_count << " (" << static_cast<double>(stats.slot_wait_ns) / 1.0e6
              << " ms); submitAsync total: " << static_cast<double>(stats.eval_wait_ns) / 1.0e6 << " ms\n";
  }

private:
  static void add(ThreadProfileStats &to, const ThreadProfileStats &from) {
#define MCTS_ADD_PROFILE_FIELD(field) to.field += from.field
    MCTS_ADD_PROFILE_FIELD(select_ns);
    MCTS_ADD_PROFILE_FIELD(child_construct_ns);
    MCTS_ADD_PROFILE_FIELD(node_init_ns);
    MCTS_ADD_PROFILE_FIELD(eval_wait_ns);
    MCTS_ADD_PROFILE_FIELD(backpressure_wait_ns);
    MCTS_ADD_PROFILE_FIELD(buffer_swap_wait_ns);
    MCTS_ADD_PROFILE_FIELD(backup_ns);
    MCTS_ADD_PROFILE_FIELD(try_simulate_total_ns);
    MCTS_ADD_PROFILE_FIELD(slot_wait_ns);
    MCTS_ADD_PROFILE_FIELD(encoding_ns);
    MCTS_ADD_PROFILE_FIELD(total_descents);
    MCTS_ADD_PROFILE_FIELD(collisions);
    MCTS_ADD_PROFILE_FIELD(end_node_hits);
    MCTS_ADD_PROFILE_FIELD(nodes_allocated);
    MCTS_ADD_PROFILE_FIELD(metrics_cas_retries);
    MCTS_ADD_PROFILE_FIELD(metrics_cas_updates);
    MCTS_ADD_PROFILE_FIELD(backup_factors_cas_retries);
    MCTS_ADD_PROFILE_FIELD(backup_factors_cas_updates);
    MCTS_ADD_PROFILE_FIELD(slot_wait_count);
    MCTS_ADD_PROFILE_FIELD(simulations);
#undef MCTS_ADD_PROFILE_FIELD
  }

  mutable std::mutex mutex_;
  ThreadProfileStats total_;
  std::chrono::steady_clock::time_point wall_start_ = std::chrono::steady_clock::now();
};

inline void reset_thread_stats() { thread_stats() = {}; }
inline void merge_thread_stats() { ProfileAggregator::instance().merge(thread_stats()); }

class WorkerProfileScope {
public:
  WorkerProfileScope() { reset_thread_stats(); }
  ~WorkerProfileScope() { merge_thread_stats(); }
};

class BatchWorkerProfileScope {
public:
  BatchWorkerProfileScope() { reset_batch_thread_stats(); }
  ~BatchWorkerProfileScope() { merge_batch_thread_stats(); }
};

} // namespace MCTSProfiler

#define MCTS_PROFILE_SCOPE(field)                                                                                      \
  MCTSProfiler::ScopeTimer MCTS_PROFILE_JOIN(mcts_profile_timer_, __LINE__)(MCTSProfiler::thread_stats().field)
#define MCTS_PROFILE_INFER_SCOPE(field)                                                                                \
  MCTSProfiler::ScopeTimer MCTS_PROFILE_JOIN(mcts_infer_timer_, __LINE__)(MCTSProfiler::sync_batch_generation().field)
#define MCTS_PROFILE_INCREMENT(field) (++MCTSProfiler::thread_stats().field)
#define MCTS_PROFILE_ADD(field, value) (MCTSProfiler::thread_stats().field += static_cast<uint64_t>(value))
#define MCTS_PROFILE_CAS_RETRY(field) (++MCTSProfiler::thread_stats().field, true)
#define MCTS_PROFILE_RESET_THREAD() MCTSProfiler::reset_thread_stats()
#define MCTS_PROFILE_MERGE_THREAD() MCTSProfiler::merge_thread_stats()
#define MCTS_PROFILE_WORKER_SCOPE() MCTSProfiler::WorkerProfileScope mcts_profile_worker_scope
#define MCTS_PROFILE_BATCH_WORKER_SCOPE() MCTSProfiler::BatchWorkerProfileScope mcts_profile_batch_worker_scope
#define MCTS_PROFILE_BATCH_RECORD(size) MCTSProfiler::record_batch_size(static_cast<uint64_t>(size))
#define MCTS_PROFILE_BATCH_MERGE() MCTSProfiler::merge_batch_thread_stats()
#define MCTS_PROFILE_PRINT_BATCHES() MCTSProfiler::BatchProfileAggregator::instance().print()
#else
#define MCTS_PROFILE_SCOPE(field) ((void)0)
#define MCTS_PROFILE_INFER_SCOPE(field) ((void)0)
#define MCTS_PROFILE_INCREMENT(field) ((void)0)
#define MCTS_PROFILE_ADD(field, value) ((void)0)
#define MCTS_PROFILE_CAS_RETRY(field) true
#define MCTS_PROFILE_RESET_THREAD() ((void)0)
#define MCTS_PROFILE_MERGE_THREAD() ((void)0)
#define MCTS_PROFILE_WORKER_SCOPE() ((void)0)
#define MCTS_PROFILE_BATCH_WORKER_SCOPE() ((void)0)
#define MCTS_PROFILE_BATCH_RECORD(size) ((void)0)
#define MCTS_PROFILE_BATCH_MERGE() ((void)0)
#define MCTS_PROFILE_PRINT_BATCHES() ((void)0)
#endif
