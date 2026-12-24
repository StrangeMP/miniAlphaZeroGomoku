#include "network.hpp"
#include "config.hpp"
#include "forbid.hpp"
#include "mcts_profiler.hpp"
#include <NvInfer.h>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace MCTS {
void NodePostEvalCallback(Node *node, const Network::PolicyOut_T &policy, const Network::ValueOut_T value);
}

namespace {
using namespace Network;
using Node = MCTS::Node;

static_assert(std::is_trivially_copyable_v<Network::BinaryIn_T>);
static_assert(std::is_trivially_copyable_v<Network::GlobalIn_T>);
static_assert(std::is_trivially_copyable_v<Network::PolicyOut_T>);
static_assert(std::is_trivially_copyable_v<Network::ValueOut_T>);

constexpr const char *kInputBinaryName = "input_spatial";
constexpr const char *kInputGlobalName = "input_global";
constexpr const char *kOutputPolicyName = "policy_logits";
constexpr const char *kOutputValueName = "value_logits";

void encodeInput(const Matrix<Utils::STONE_COLOR, BOARD_SIZE, BOARD_SIZE> &board, Utils::STONE_COLOR player,
                 BinaryIn_T &binary, GlobalIn_T &global) {
  // BatchBuffer pre-initializes constant planes once (binary[0]=1, binary[5..21]=0, global[4]=global[6]=1, others=0).
  global[5] = player == Utils::BLACK ? -1.0f : 1.0f;
  std::memset(&binary[1][0][0], 0, 4 * Config::BOARD_SQUARES * sizeof(Network::WEIGHT_T));

  ForbidChecker f(board);
  for (int r = 0; r < static_cast<int>(BOARD_SIZE); ++r) {
    for (int c = 0; c < static_cast<int>(BOARD_SIZE); ++c) {
      const auto stone = board[r][c];
      if (stone == player) {
        binary[1][r][c] = 1.0f;
      } else if (stone != Utils::EMPTY) {
        binary[2][r][c] = 1.0f;
      } else if (f.isForbidden(r, c)) {
        if (player == Utils::BLACK) {
          binary[3][r][c] = 1.0f;
        } else {
          binary[4][r][c] = 1.0f;
        }
      }
    }
  }
}

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + " failed (" + std::to_string(static_cast<int>(status)) +
                             "): " + cudaGetErrorString(status));
  }
}

struct BatchBuffer {
  static constexpr uint32_t SEALED_BIT = 1u << 31;
  static constexpr uint32_t COUNT_MASK = ~SEALED_BIT;

  static constexpr uint64_t pack_state(uint32_t epoch, uint32_t claimed) noexcept {
    return (static_cast<uint64_t>(epoch) << 32) | static_cast<uint64_t>(claimed);
  }
  static constexpr uint32_t state_epoch(uint64_t s) noexcept { return static_cast<uint32_t>(s >> 32); }
  static constexpr uint32_t state_claimed(uint64_t s) noexcept { return static_cast<uint32_t>(s & 0xFFFFFFFFu); }

  // Two-phase commit counters: upper 32 bits = epoch (prevents ABA), lower 32 bits = [SEALED_BIT | claimed_count]
  std::atomic<uint64_t> state{pack_state(0, SEALED_BIT)};
  std::atomic<uint32_t> committed{0}; // slots finished writing host_input & nodes

  // Standard cacheable pinned host memory (cudaMallocHost — NOT WriteCombined)
  float *host_binary_input = nullptr; // B * INPUT_ELEMS
  float *host_global_input = nullptr; // B * GLOBAL_ELEMS
  float *host_policy = nullptr;       // B * POLICY_ELEMS
  float *host_value = nullptr;        // B * VALUE_ELEMS

  // Coupled MCTS nodes for inline backup
  std::vector<Node *> nodes;

  BatchBuffer() = default;
  ~BatchBuffer() { destroy(); }

  BatchBuffer(const BatchBuffer &) = delete;
  BatchBuffer &operator=(const BatchBuffer &) = delete;
  BatchBuffer(BatchBuffer &&) = delete;
  BatchBuffer &operator=(BatchBuffer &&) = delete;

  uint32_t seal() noexcept {
    const uint64_t old_state = state.fetch_or(static_cast<uint64_t>(SEALED_BIT), std::memory_order::relaxed);
    return state_claimed(old_state) & COUNT_MASK;
  }

  void openForEpoch(uint32_t epoch) noexcept {
    committed.store(0, std::memory_order::relaxed);
    state.store(pack_state(epoch, 0), std::memory_order::relaxed);
  }

  void destroy() noexcept {
    for (float **buffer : {&host_value, &host_policy, &host_global_input, &host_binary_input}) {
      if (*buffer != nullptr) {
        cudaFreeHost(*buffer);
        *buffer = nullptr;
      }
    }
    nodes.clear();
  }

  void init(size_t batch_size) {
    try {
      nodes.assign(batch_size, nullptr);
      const size_t bin_bytes = batch_size * sizeof(BinaryIn_T);
      const size_t glob_bytes = batch_size * sizeof(GlobalIn_T);
      check_cuda(cudaMallocHost(&host_binary_input, bin_bytes), "cudaMallocHost(binary)");
      check_cuda(cudaMallocHost(&host_global_input, glob_bytes), "cudaMallocHost(global)");
      check_cuda(cudaMallocHost(&host_policy, batch_size * sizeof(PolicyOut_T)), "cudaMallocHost(policy)");
      check_cuda(cudaMallocHost(&host_value, batch_size * sizeof(ValueOut_T)), "cudaMallocHost(value)");

      // Pre-initialize invariant input features once per buffer slot.
      std::memset(host_binary_input, 0, bin_bytes);
      std::memset(host_global_input, 0, glob_bytes);
      auto *binaries = reinterpret_cast<BinaryIn_T *>(host_binary_input);
      auto *globals = reinterpret_cast<GlobalIn_T *>(host_global_input);
      for (size_t i = 0; i < batch_size; ++i) {
        for (size_t r = 0; r < Config::BOARD_SIZE; ++r) {
          for (size_t c = 0; c < Config::BOARD_SIZE; ++c) {
            binaries[i][0][r][c] = 1.0f;
          }
        }
        globals[i][4] = 1.0f; // 有禁
        globals[i][6] = 1.0f; // 使用禁手特征
      }
    } catch (...) {
      destroy();
      throw;
    }
  }
};

class TrtLogger : public nvinfer1::ILogger {
  void log(Severity severity, const char *msg) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::fprintf(stderr, "[TensorRT] %s\n", msg);
    }
  }
};

class TensorRTRunner {
public:
  TensorRTRunner() = default;
  ~TensorRTRunner() { cleanup_cuda(); }

  TensorRTRunner(const TensorRTRunner &) = delete;
  TensorRTRunner &operator=(const TensorRTRunner &) = delete;
  TensorRTRunner(TensorRTRunner &&) = delete;
  TensorRTRunner &operator=(TensorRTRunner &&) = delete;

  bool hasWork() const noexcept { return using_batch != nullptr; }

  void launchAsync(BatchBuffer *batch, uint32_t batch_size) {
    assert(batch != nullptr);
    assert(batch_size > 0 && batch_size <= max_batch_size);
    assert(using_batch == nullptr);

    const size_t bin_bytes = static_cast<size_t>(batch_size) * sizeof(Network::BinaryIn_T);
    const size_t glob_bytes = static_cast<size_t>(batch_size) * sizeof(Network::GlobalIn_T);
    const size_t pol_bytes = static_cast<size_t>(batch_size) * sizeof(Network::PolicyOut_T);
    const size_t val_bytes = static_cast<size_t>(batch_size) * sizeof(Network::ValueOut_T);
    using_batch = batch;
    using_batch_size = batch_size;

    {
      MCTS_NVTX_SCOPE("CUDA H2D copies");
      check_cuda(cudaMemcpyAsync(d_binary, batch->host_binary_input, bin_bytes, cudaMemcpyHostToDevice, stream),
                 "cudaMemcpyAsync(H2D binary)");
      check_cuda(cudaMemcpyAsync(d_global, batch->host_global_input, glob_bytes, cudaMemcpyHostToDevice, stream),
                 "cudaMemcpyAsync(H2D global)");
    }

    const int batch_size_int = static_cast<int>(batch_size);
    if (batch_size_int != last_batch_size) {
      MCTS_NVTX_SCOPE("TensorRT setInputShape");
      set_shapes(batch_size_int);
    }

    {
      MCTS_NVTX_SCOPE("TensorRT enqueueV3");
      if (!context->enqueueV3(stream)) {
        throw std::runtime_error("TensorRT enqueueV3 failed for batch_size=" + std::to_string(batch_size));
      }
    }

    {
      MCTS_NVTX_SCOPE("CUDA D2H copies");
      check_cuda(cudaMemcpyAsync(batch->host_policy, d_policy, pol_bytes, cudaMemcpyDeviceToHost, stream),
                 "cudaMemcpyAsync(D2H policy)");
      check_cuda(cudaMemcpyAsync(batch->host_value, d_value, val_bytes, cudaMemcpyDeviceToHost, stream),
                 "cudaMemcpyAsync(D2H value)");
    }

    check_cuda(cudaEventRecord(event, stream), "cudaEventRecord");
  }

  void init(nvinfer1::ICudaEngine *engine, size_t max_batch) {
    try {
      max_batch_size = static_cast<uint32_t>(max_batch);
      context.reset(engine->createExecutionContext());
      if (!context) {
        throw std::runtime_error("Failed to create TensorRT execution context");
      }

      check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
      check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreateWithFlags");

      const size_t max_bin_bytes = max_batch * sizeof(Network::BinaryIn_T);
      const size_t max_glob_bytes = max_batch * sizeof(Network::GlobalIn_T);
      const size_t max_pol_bytes = max_batch * sizeof(Network::PolicyOut_T);
      const size_t max_val_bytes = max_batch * sizeof(Network::ValueOut_T);

      // Sanity-check that the loaded engine matches our C++ buffer sizes.
      set_shapes(static_cast<int>(max_batch));
      verify_tensor_bytes(kInputBinaryName, max_bin_bytes);
      verify_tensor_bytes(kInputGlobalName, max_glob_bytes);
      verify_tensor_bytes(kOutputPolicyName, max_pol_bytes);
      verify_tensor_bytes(kOutputValueName, max_val_bytes);

      check_cuda(cudaMalloc(&d_binary, max_bin_bytes), "cudaMalloc(binary)");
      check_cuda(cudaMalloc(&d_global, max_glob_bytes), "cudaMalloc(global)");
      check_cuda(cudaMalloc(&d_policy, max_pol_bytes), "cudaMalloc(policy)");
      check_cuda(cudaMalloc(&d_value, max_val_bytes), "cudaMalloc(value)");

      // Bind device tensor addresses once at startup (pointers never change).
      if (!context->setTensorAddress(kInputBinaryName, d_binary) ||
          !context->setTensorAddress(kInputGlobalName, d_global) ||
          !context->setTensorAddress(kOutputPolicyName, d_policy) ||
          !context->setTensorAddress(kOutputValueName, d_value)) {
        throw std::runtime_error("TensorRT rejected a device tensor address");
      }
    } catch (...) {
      cleanup_cuda();
      throw;
    }
  }

  std::pair<BatchBuffer *, uint32_t> syncOnCudaEvent() {
    if (using_batch != nullptr) [[likely]] {
      BatchBuffer *ret = using_batch;
      const uint32_t count = using_batch_size;
      {
        MCTS_NVTX_SCOPE("CUDA event synchronize");
        check_cuda(cudaEventSynchronize(event), "cudaEventSynchronize");
      }
      using_batch = nullptr;
      using_batch_size = 0;
      return {ret, count};
    }
    return {nullptr, 0};
  }

private:
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  cudaEvent_t event = nullptr;
  BatchBuffer *using_batch = nullptr;
  uint32_t using_batch_size = 0;
  uint32_t max_batch_size = 0;

  // Device buffers
  void *d_binary = nullptr;
  void *d_global = nullptr;
  void *d_policy = nullptr;
  void *d_value = nullptr;

  int last_batch_size = -1;

  void cleanup_cuda() noexcept {
    if (stream != nullptr) {
      cudaStreamSynchronize(stream);
    }
    context.reset();
    for (void **ptr : {&d_value, &d_policy, &d_global, &d_binary}) {
      if (*ptr != nullptr) {
        cudaFree(*ptr);
        *ptr = nullptr;
      }
    }
    if (event != nullptr) {
      cudaEventDestroy(event);
      event = nullptr;
    }
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
    using_batch = nullptr;
    using_batch_size = 0;
  }

  void set_shapes(int batch_size) {
    const nvinfer1::Dims4 bin_dims(batch_size, Network::IN_BIN_CHANNELS, Network::TENSOR_SIZE, Network::TENSOR_SIZE);
    const nvinfer1::Dims2 glob_dims(batch_size, Network::IN_GLOBAL_CHANNELS);

    if (!context->setInputShape(kInputBinaryName, bin_dims) || !context->setInputShape(kInputGlobalName, glob_dims) ||
        !context->allInputDimensionsSpecified()) {
      throw std::runtime_error("TensorRT rejected input shape for batch_size=" + std::to_string(batch_size));
    }
    last_batch_size = batch_size;
  }

  void verify_tensor_bytes(const char *name, size_t expected_bytes) const {
    const nvinfer1::Dims dims = context->getTensorShape(name);
    size_t elements = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
      elements *= static_cast<size_t>(dims.d[i]);
    }
    if (dims.nbDims <= 0 || elements * sizeof(float) != expected_bytes) {
      throw std::runtime_error(std::string("Tensor byte-size mismatch for ") + name);
    }
  }
};

struct SyncRunner {
  TensorRTRunner runner;
  BatchBuffer batch_buffer;
  std::mutex mutex;

  SyncRunner() = default;
  void evalSync(const Utils::Board &board, Utils::STONE_COLOR player_color, PolicyOut_T &policy, ValueOut_T &value) {
    std::lock_guard lock(mutex);
    BinaryIn_T &binary_input = *reinterpret_cast<BinaryIn_T *>(batch_buffer.host_binary_input);
    GlobalIn_T &global_input = *reinterpret_cast<GlobalIn_T *>(batch_buffer.host_global_input);
    encodeInput(board, player_color, binary_input, global_input);
    runner.launchAsync(&batch_buffer, 1);
    auto [batch, count] = runner.syncOnCudaEvent();
    if (batch == nullptr || count != 1) {
      throw std::runtime_error("SyncRunner failed to get a completed batch");
    }
    policy = *reinterpret_cast<PolicyOut_T *>(batch->host_policy);
    value = *reinterpret_cast<ValueOut_T *>(batch->host_value);
  }
  void init(nvinfer1::ICudaEngine *engine) {
    batch_buffer.init(1);
    runner.init(engine, 1);
  }
};

} // namespace

class InferEngine::Impl {
  static_assert(Config::NUM_BATCH_BUFFERS >= 3, "Triple-buffering requires at least 3 BatchBuffers");

  const uint32_t max_batch_size_;
  const uint32_t max_in_flight_;
  const std::chrono::microseconds batch_timeout_;

  std::atomic<uint32_t> in_flight{0};
  std::array<BatchBuffer, Config::NUM_BATCH_BUFFERS> batch_buffers;
  std::atomic<uint64_t> active_epoch{0};

  std::mutex wake_mutex_;
  std::condition_variable wake_cv_;
  std::atomic<bool> flush_requested_{false};
  std::atomic<bool> stop_requested_{false};

  TrtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  TensorRTRunner trt_runners[2];
  SyncRunner sync_runner;

  TensorRTRunner *prev_runner = &trt_runners[1];
  TensorRTRunner *curr_runner = &trt_runners[0];

  std::thread thread;

public:
  Impl()
      : max_batch_size_(static_cast<uint32_t>(Config::get().max_batch_size)),
        max_in_flight_(2u * max_batch_size_), batch_timeout_(Config::get().batch_timeout),
        runtime(nvinfer1::createInferRuntime(logger)) {
    const auto &cfg = Config::get();
    if (!runtime) {
      throw std::runtime_error("Failed to create TensorRT runtime");
    }
    std::ifstream engine_file(cfg.engine_path, std::ios::binary);
    if (!engine_file) {
      throw std::runtime_error("Failed to open engine file: " + cfg.engine_path);
    }
    std::istreambuf_iterator<char> begin(engine_file), end;
    std::vector<char> engine_data(begin, end);
    engine.reset(runtime->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    if (!engine) {
      throw std::runtime_error("Failed to deserialize TensorRT engine: " + cfg.engine_path);
    }
    for (auto &buf : batch_buffers) {
      buf.init(max_batch_size_);
    }
    for (auto &runner : trt_runners) {
      runner.init(engine.get(), max_batch_size_);
    }
    sync_runner.init(engine.get());
    // Open buffer 0 for epoch 0; buffers 1 and 2 start sealed.
    batch_buffers[0].openForEpoch(0);
    thread = std::thread(&Impl::workerLoop, this);
  }

  ~Impl() {
    stop_requested_.store(true, std::memory_order::relaxed);
    notifyWorker();
    if (thread.joinable()) {
      thread.join();
    }
  }

  void acquirePermit();
  void releasePermit();
  void submitAsync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color);
  void evalSync(const Utils::Board &board, Utils::STONE_COLOR player_color, PolicyOut_T &policy, ValueOut_T &value);
  void requestFlush();
  void drain();

private:
  void notifyWorker() noexcept {
    {
      std::lock_guard lock(wake_mutex_);
    }
    wake_cv_.notify_one();
  }

  void workerLoop();
  void syncAndFinalizeBatch(TensorRTRunner *runner);
};

void InferEngine::Impl::acquirePermit() {
  // Backpressure: cap in-flight leaves at max_in_flight_ = 2 * B before descending the MCTS tree.
  uint32_t cur = in_flight.load(std::memory_order::relaxed);
  while (cur >= max_in_flight_ ||
         !in_flight.compare_exchange_weak(cur, cur + 1u, std::memory_order::relaxed, std::memory_order::relaxed)) {
    if (cur >= max_in_flight_) {
      MCTS_PROFILE_SCOPE(backpressure_wait_ns);
      MCTS_NVTX_SCOPE("Backpressure wait (in_flight)");
      in_flight.wait(cur, std::memory_order::relaxed);
      cur = in_flight.load(std::memory_order::relaxed);
    }
  }
}

void InferEngine::Impl::releasePermit() {
  in_flight.fetch_sub(1u, std::memory_order::relaxed);
  in_flight.notify_one();
}

void InferEngine::Impl::submitAsync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color) {
  assert(node != nullptr);
  MCTS_PROFILE_SCOPE(eval_wait_ns);

  // Caller already holds an in_flight permit acquired via acquirePermit().
  // Reserve a slot in the current active buffer using epoch-tagged CAS (ABA-free).
  // Acquire on active_epoch synchronizes with workerLoop's release store after openForEpoch & previous buffer drain.
  uint64_t epoch = active_epoch.load(std::memory_order::acquire);
  BatchBuffer *batch = &batch_buffers[epoch % Config::NUM_BATCH_BUFFERS];
  uint32_t slot_index = 0;

  while (true) {
    uint64_t s = batch->state.load(std::memory_order::relaxed);
    const uint32_t buf_epoch = BatchBuffer::state_epoch(s);
    const uint32_t claimed = BatchBuffer::state_claimed(s);

    if (buf_epoch != static_cast<uint32_t>(epoch) || (claimed & BatchBuffer::SEALED_BIT) != 0 ||
        claimed >= max_batch_size_) {
      if (active_epoch.load(std::memory_order::relaxed) == epoch) {
        if (buf_epoch == static_cast<uint32_t>(epoch) && claimed == max_batch_size_) {
          notifyWorker();
        }
        MCTS_PROFILE_SCOPE(buffer_swap_wait_ns);
        MCTS_NVTX_SCOPE("Buffer swap wait (active_epoch)");
        active_epoch.wait(epoch, std::memory_order::relaxed);
      }
      epoch = active_epoch.load(std::memory_order::acquire);
      batch = &batch_buffers[epoch % Config::NUM_BATCH_BUFFERS];
      continue;
    }

    if (batch->state.compare_exchange_weak(s, BatchBuffer::pack_state(buf_epoch, claimed + 1u),
                                           std::memory_order::relaxed, std::memory_order::relaxed)) {
      slot_index = claimed;
      break;
    }
  }

  // Direct zero-copy encode into pinned host buffer.
  batch->nodes[slot_index] = node;
  {
    MCTS_PROFILE_SCOPE(encoding_ns);
    MCTS_NVTX_SCOPE("Input encode (zero-copy)");
    encodeInput(board, player_color, reinterpret_cast<BinaryIn_T *>(batch->host_binary_input)[slot_index],
                reinterpret_cast<GlobalIn_T *>(batch->host_global_input)[slot_index]);
  }

  // Two-phase commit: release written input & node pointer to the inference thread.
  const uint32_t committed = batch->committed.fetch_add(1u, std::memory_order::release) + 1u;
  if (slot_index == 0 || committed == max_batch_size_) {
    notifyWorker();
  }
}

void InferEngine::Impl::evalSync(const Utils::Board &board, Utils::STONE_COLOR player_color, PolicyOut_T &policy,
                                 ValueOut_T &value) {
  sync_runner.evalSync(board, player_color, policy, value);
}

void InferEngine::Impl::requestFlush() {
  flush_requested_.store(true, std::memory_order::relaxed);
  notifyWorker();
}

void InferEngine::Impl::drain() {
  // Acquire synchronizes with syncAndFinalizeBatch's release fetch_sub so NodePostEvalCallback
  // (non-atomic Node accesses & relaxed metrics updates) happens-before next_move_idx()/apply_move().
  uint32_t cur = in_flight.load(std::memory_order::acquire);
  while (cur > 0) {
    requestFlush();
    in_flight.wait(cur, std::memory_order::relaxed);
    cur = in_flight.load(std::memory_order::acquire);
  }
}

void InferEngine::Impl::syncAndFinalizeBatch(TensorRTRunner *runner) {
  if (!runner->hasWork()) {
    return;
  }

  std::pair<BatchBuffer *, uint32_t> done;
  {
    MCTS_PROFILE_INFER_SCOPE(gpu_sync_ns);
    done = runner->syncOnCudaEvent();
  }
  auto [batch, count] = done;

  const PolicyOut_T *policy_ptr = reinterpret_cast<const PolicyOut_T *>(batch->host_policy);
  const ValueOut_T *value_ptr = reinterpret_cast<const ValueOut_T *>(batch->host_value);
  {
    MCTS_PROFILE_INFER_SCOPE(inline_backup_ns);
    MCTS_NVTX_SCOPE("Inline backup callbacks");
    for (uint32_t i = 0; i < count; ++i) {
      MCTS::NodePostEvalCallback(batch->nodes[i], policy_ptr[i], value_ptr[i]);
    }
  }

  // Flush inference-thread profile counters BEFORE releasing in_flight so drain() sees final stats.
  MCTS_PROFILE_BATCH_MERGE();

  // Buffer stays SEALED until workerLoop opens it for its next epoch (prevents ABA).
  in_flight.fetch_sub(count, std::memory_order::release);
  in_flight.notify_all();
}

void InferEngine::Impl::workerLoop() {
  MCTS_PROFILE_BATCH_WORKER_SCOPE();
  uint64_t e = 0;

  while (true) {
    BatchBuffer &batch = batch_buffers[e % Config::NUM_BATCH_BUFFERS];

    auto get_claimed = [&batch]() noexcept -> uint32_t {
      return BatchBuffer::state_claimed(batch.state.load(std::memory_order::relaxed)) & BatchBuffer::COUNT_MASK;
    };

    const bool has_prev = prev_runner->hasWork();
    uint32_t claimed = get_claimed();

    // Idle path: sleep until work or stop arrives.
    if (claimed == 0 && !has_prev) {
      std::unique_lock lock(wake_mutex_);
      wake_cv_.wait(lock, [&] { return stop_requested_.load(std::memory_order::relaxed) || get_claimed() > 0; });
      claimed = get_claimed();
      if (stop_requested_.load(std::memory_order::relaxed) && claimed == 0) {
        break;
      }
    }

    // Wait up to batch_timeout_ for the active buffer to fill, unless flush/stop was requested.
    if (claimed < max_batch_size_ && !flush_requested_.load(std::memory_order::relaxed) &&
        !stop_requested_.load(std::memory_order::relaxed)) {
      MCTS_PROFILE_INFER_SCOPE(batch_wait_ns);
      MCTS_NVTX_SCOPE("Batch fill wait");
      const auto deadline = std::chrono::steady_clock::now() + batch_timeout_;
      std::unique_lock lock(wake_mutex_);
      wake_cv_.wait_until(lock, deadline, [&] {
        return get_claimed() >= max_batch_size_ || flush_requested_.load(std::memory_order::relaxed) ||
               stop_requested_.load(std::memory_order::relaxed);
      });
    }

    flush_requested_.store(false, std::memory_order::relaxed);
    claimed = get_claimed();

    if (claimed > 0) {
      // Seal active buffer and immediately publish the next free buffer so search threads don't stall.
      const uint32_t final_count = batch.seal();
      assert(final_count > 0);
      const uint64_t next_epoch = e + 1;
      batch_buffers[next_epoch % Config::NUM_BATCH_BUFFERS].openForEpoch(static_cast<uint32_t>(next_epoch));
      active_epoch.store(next_epoch, std::memory_order::release);
      active_epoch.notify_all();
      e = next_epoch;

      // Two-phase commit wait: ensure all search threads finished writing `batch`.
      if (batch.committed.load(std::memory_order::acquire) < final_count) {
        MCTS_PROFILE_INFER_SCOPE(commit_wait_ns);
        MCTS_NVTX_SCOPE("Two-phase commit wait");
        uint32_t spin = 0;
        while (batch.committed.load(std::memory_order::acquire) < final_count) {
          if (++spin >= 64) {
            std::this_thread::yield();
          }
        }
      }

      // Overlap: launch batch N+1 on curr_runner BEFORE syncing & backing up batch N on prev_runner.
      MCTS_PROFILE_BATCH_RECORD(final_count);
      {
        MCTS_PROFILE_INFER_SCOPE(launch_ns);
        curr_runner->launchAsync(&batch, final_count);
      }
      syncAndFinalizeBatch(prev_runner);
      std::swap(curr_runner, prev_runner);
    } else {
      // Active buffer is empty: drain any previous GPU batch in flight.
      syncAndFinalizeBatch(prev_runner);
      const bool stopping = stop_requested_.load(std::memory_order::relaxed);
      if (stopping && get_claimed() == 0) {
        break;
      }
    }
  }

  // Final drain on shutdown.
  syncAndFinalizeBatch(prev_runner);
  syncAndFinalizeBatch(curr_runner);
  MCTS_PROFILE_BATCH_MERGE();
}

InferEngine::InferEngine() : impl_(std::make_unique<Impl>()) {}

InferEngine::~InferEngine() = default;

InferEngine &InferEngine::getInstance() {
  static InferEngine instance;
  return instance;
}

void InferEngine::acquirePermit() { impl_->acquirePermit(); }

void InferEngine::releasePermit() { impl_->releasePermit(); }

void InferEngine::submitAsync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color) {
  impl_->submitAsync(node, board, player_color);
}

void InferEngine::evalSync(const Utils::Board &board, Utils::STONE_COLOR player_color, PolicyOut_T &policy,
                           ValueOut_T &value) {
  impl_->evalSync(board, player_color, policy, value);
}

void InferEngine::requestFlush() { impl_->requestFlush(); }

void InferEngine::drain() { impl_->drain(); }
