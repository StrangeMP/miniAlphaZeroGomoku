#include "network.hpp"
#include "config.hpp"
#include "forbid.hpp"
#include "mcts_profiler.hpp"
#include <NvInfer.h>
#include <cassert>
#include <cstddef>
#include <cuda_runtime.h>
#include <fstream>
#include <functional>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <type_traits>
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
  global = GlobalIn_T{};
  global[4] = 1.0f; // 有禁
  global[6] = 1.0f; // 使用禁手特征
  global[5] = player == Utils::BLACK ? -1.0f : 1.0f;

  for (size_t r = 0; r < Config::BOARD_SIZE; ++r) {
    for (size_t c = 0; c < Config::BOARD_SIZE; ++c) {
      binary[0][r][c] = 1.0f;
    }
  }
  memset(&binary[1][0][0], 0.0f, (IN_BIN_CHANNELS - 1) * Config::BOARD_SQUARES * sizeof(Network::WEIGHT_T));

  ForbidChecker f(board);
  for (int r = 0; r < BOARD_SIZE; ++r) {
    for (int c = 0; c < BOARD_SIZE; ++c) {
      const auto stone = board[r][c];
      if (stone == player) {
        binary[1][r][c] = 1.0f;
      } else if (stone != Utils::EMPTY) {
        binary[2][r][c] = 1.0f;
      }

      if (f.isForbidden(r, c)) {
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

  // Two-phase commit counters
  std::atomic<uint32_t> claimed{0};   // [SEALED_BIT | reserved slot count]
  std::atomic<uint32_t> committed{0}; // slots finished writing host_input & nodes

  // Standard cacheable pinned host memory (cudaMallocHost — NOT WriteCombined)
  float *host_binary_input = nullptr; // B * INPUT_ELEMS
  float *host_global_input = nullptr; // B * GLOBAL_ELEMS
  float *host_policy = nullptr;       // B * POLICY_ELEMS
  float *host_value = nullptr;        // B * VALUE_ELEMS

  // Coupled MCTS nodes for inline backup
  std::array<Node *, Config::MAX_BATCH_SIZE> nodes{}; // pre-sized to B

  uint32_t seal() noexcept {
    uint32_t old_claimed = claimed.load(std::memory_order::relaxed);
    uint32_t new_claimed = old_claimed | SEALED_BIT;
    while (!claimed.compare_exchange_weak(old_claimed, new_claimed, std::memory_order::release,
                                          std::memory_order::relaxed)) {
      new_claimed = old_claimed | SEALED_BIT;
    }
    return old_claimed & COUNT_MASK;
  }

  void destroy() noexcept {
    std::reference_wrapper<float *> host_buffers[] = {host_value, host_policy, host_global_input, host_binary_input};
    for (auto &buffer : host_buffers) {
      if (buffer.get()) {
        cudaFreeHost(buffer.get());
      }
    }
  }

  BatchBuffer() {
    try {
      check_cuda(cudaMallocHost(&host_binary_input, Config::MAX_BATCH_SIZE * sizeof(BinaryIn_T)),
                 "cudaMallocHost(binary)");
      check_cuda(cudaMallocHost(&host_global_input, Config::MAX_BATCH_SIZE * sizeof(GlobalIn_T)),
                 "cudaMallocHost(global)");
      check_cuda(cudaMallocHost(&host_policy, Config::MAX_BATCH_SIZE * sizeof(PolicyOut_T)), "cudaMallocHost(policy)");
      check_cuda(cudaMallocHost(&host_value, Config::MAX_BATCH_SIZE * sizeof(ValueOut_T)), "cudaMallocHost(value)");
    } catch (const std::exception &e) {
      destroy();
      throw;
    }
  }

  ~BatchBuffer() { destroy(); }
};

class TrtLogger : public nvinfer1::ILogger {
  void log(Severity severity, const char *msg) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::println(stderr, "[TensorRT] {}", msg);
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

  void launchAsync(BatchBuffer *batch, size_t batch_size) {
    assert(batch_size > 0);

    const size_t bin_bytes = batch_size * sizeof(Network::BinaryIn_T);
    const size_t glob_bytes = batch_size * sizeof(Network::GlobalIn_T);
    const size_t pol_bytes = batch_size * sizeof(Network::PolicyOut_T);
    const size_t val_bytes = batch_size * sizeof(Network::ValueOut_T);
    using_batch = batch;

    {
      MCTS_NVTX_SCOPE("CUDA H2D copies");
      check_cuda(cudaMemcpyAsync(d_binary, batch->host_binary_input, bin_bytes, cudaMemcpyHostToDevice, stream),
                 "cudaMemcpyAsync(H2D binary)");
      check_cuda(cudaMemcpyAsync(d_global, batch->host_global_input, glob_bytes, cudaMemcpyHostToDevice, stream),
                 "cudaMemcpyAsync(H2D global)");
    }

    if (batch_size != last_batch_size) {
      set_shapes(batch_size);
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

  void init(nvinfer1::ICudaEngine *engine) {
    try {
      context.reset(engine->createExecutionContext());
      if (!context) {
        throw std::runtime_error("Failed to create TensorRT execution context");
      }

      check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
      check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreateWithFlags");

      // Allocate one set of pinned host buffers and device buffers for MAX_BATCH_SIZE.
      const size_t max_bin_bytes = Config::MAX_BATCH_SIZE * sizeof(Network::BinaryIn_T);
      const size_t max_glob_bytes = Config::MAX_BATCH_SIZE * sizeof(Network::GlobalIn_T);
      const size_t max_pol_bytes = Config::MAX_BATCH_SIZE * sizeof(Network::PolicyOut_T);
      const size_t max_val_bytes = Config::MAX_BATCH_SIZE * sizeof(Network::ValueOut_T);

      // Sanity-check that the loaded engine matches our C++ buffer sizes.
      set_shapes(Config::MAX_BATCH_SIZE);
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

  BatchBuffer *syncOnCudaEvent() {
    BatchBuffer *ret = nullptr;
    if (using_batch) [[likely]] {
      ret = using_batch;
      check_cuda(cudaEventSynchronize(event), "cudaEventSynchronize");
      using_batch = nullptr;
    }
    return ret;
  }

private:
  std::unique_ptr<nvinfer1::IExecutionContext> context;
  cudaStream_t stream = nullptr;
  cudaEvent_t event;
  BatchBuffer *using_batch = nullptr;

  // Device buffers
  void *d_binary = nullptr;
  void *d_global = nullptr;
  void *d_policy = nullptr;
  void *d_value = nullptr;

  int last_batch_size = -1;

  void cleanup_cuda() noexcept {
    std::reference_wrapper<void *> device_buffers[] = {d_value, d_policy, d_global, d_binary};
    for (auto &ptr : device_buffers) {
      if (ptr.get() != nullptr) {
        cudaFree(ptr.get());
        ptr.get() = nullptr;
      }
    }
    if (event) {
      cudaEventDestroy(event);
      event = nullptr;
    }
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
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

} // namespace

class InferEngine::Impl {
  static constexpr uint32_t MAX_IN_FLIGHT = 2 * Config::MAX_BATCH_SIZE;
  std::atomic<uint32_t> in_flight{0};
  BatchBuffer batch_buffers[3];
  std::atomic<size_t> active_batch_index = 0;

  TrtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  TensorRTRunner trt_runners[2];
  TensorRTRunner *prev_runner = &trt_runners[1];
  TensorRTRunner *curr_runner = &trt_runners[0];

  std::jthread thread;

public:
  Impl() : runtime(nvinfer1::createInferRuntime(logger)) {
    std::ifstream engine_file(Config::ENGINE_PATH, std::ios::binary);
    if (!engine_file) {
      throw std::runtime_error(std::string("Failed to open engine file: ") + Config::ENGINE_PATH);
    }
    std::istreambuf_iterator<char> begin(engine_file), end;
    std::vector<char> engine_data(begin, end);
    engine.reset(runtime->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    for (auto &runner : trt_runners) {
      runner.init(engine.get());
    }
    thread = std::jthread(std::bind_front(&Impl::workerLoop, this));
  }
  ~Impl() { thread.request_stop(); }

  BatchBuffer *submitAsyncImpl(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color);
  void submitAsync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color);
  void evalSync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color);
  void workerLoop(std::stop_token stok);
  size_t next_batch_index(size_t current_index) const noexcept {
    return (current_index + 1) % std::size(batch_buffers);
  }

  void syncAndFinalizeBatch(TensorRTRunner *runner);
};

BatchBuffer *InferEngine::Impl::submitAsyncImpl(Node *node, const Utils::Board &board,
                                                Utils::STONE_COLOR player_color) {
  while (true) {
    if (auto in_flight_val = in_flight.fetch_add(1, std::memory_order_acquire); in_flight_val >= MAX_IN_FLIGHT) {
      in_flight.fetch_sub(1, std::memory_order_release);
      in_flight.wait(MAX_IN_FLIGHT);
    } else if (in_flight_val == 0) {
      in_flight.notify_one();
      break;
    }
  }
  auto batch_index = active_batch_index.load(std::memory_order_relaxed);
  auto *batch = &batch_buffers[batch_index];
  auto old_claimed = batch->claimed.load(std::memory_order::relaxed);
  while (true) {
    if (old_claimed & BatchBuffer::SEALED_BIT) { // batch is sealed, wait for next batch
      active_batch_index.wait(batch_index, std::memory_order::relaxed);
      batch = &batch_buffers[active_batch_index.load(std::memory_order::relaxed)];
      old_claimed = batch->claimed.load(std::memory_order::relaxed);
      continue;
    }
    if (batch->claimed.compare_exchange_strong(old_claimed, old_claimed + 1, std::memory_order_relaxed,
                                               std::memory_order_relaxed)) {
      break;
    }
  }
  auto slot_index = old_claimed;
  batch->nodes[slot_index] = node;
  encodeInput(board, player_color, reinterpret_cast<BinaryIn_T *>(batch->host_binary_input)[slot_index],
              reinterpret_cast<GlobalIn_T *>(batch->host_global_input)[slot_index]);
  batch->committed.fetch_add(1, std::memory_order_release);
  return batch;
}

void InferEngine::Impl::evalSync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color) {
  auto batch = submitAsyncImpl(node, board, player_color);
  auto count = batch->committed.load(std::memory_order_relaxed);
  // Theoretically, this could spin forever if the evaluation is processed and finished instantly, but a realistic
  // evaluation will take at least hundreds of microseconds, and there will only be nanoseconds of delay between the
  // submitAsyncImpl() returns and the time we get here, so this should be fine in practice.
  while (count != 0) {
    batch->committed.wait(count, std::memory_order::relaxed);
    count = batch->committed.load(std::memory_order_acquire);
  }
}

void InferEngine::Impl::syncAndFinalizeBatch(TensorRTRunner *runner) {
  auto batch = runner->syncOnCudaEvent();
  if (batch) {
    auto count = batch->committed.load(std::memory_order_relaxed);
    PolicyOut_T *policy_ptr = reinterpret_cast<PolicyOut_T *>(batch->host_policy);
    ValueOut_T *value_ptr = reinterpret_cast<ValueOut_T *>(batch->host_value);
    for (unsigned i = 0; i < count; ++i) {
      MCTS::NodePostEvalCallback(batch->nodes[i], policy_ptr[i], value_ptr[i]);
    }
    batch->claimed.store(0, std::memory_order_relaxed);
    batch->committed.store(0, std::memory_order_release);
    in_flight.fetch_sub(count, std::memory_order_release);
    in_flight.notify_one();
  }
}

void InferEngine::Impl::workerLoop(std::stop_token stok) {
  constexpr auto max_duration = Config::BATCH_TIMEOUT;
  auto last_launch_time = std::chrono::steady_clock::now();
  bool last_iteration_launched = false;
  while (!stok.stop_requested()) {
    in_flight.wait(0, std::memory_order::relaxed);
    auto now = std::chrono::steady_clock::now();
    bool timeout = (now - last_launch_time) >= max_duration;
    auto batch_index = active_batch_index.load(std::memory_order_relaxed);
    auto &batch = batch_buffers[batch_index];
    auto claimed = batch.claimed.load(std::memory_order_relaxed);
    if (timeout || claimed == Config::MAX_BATCH_SIZE) {
      claimed = batch.seal();
      active_batch_index.store(next_batch_index(batch_index), std::memory_order_relaxed);
      active_batch_index.notify_all();
      while (batch.committed.load(std::memory_order::acquire) != claimed)
        ;
      curr_runner->launchAsync(&batch, claimed);
      syncAndFinalizeBatch(prev_runner);
      std::swap(curr_runner, prev_runner);
      last_launch_time = std::chrono::steady_clock::now();
      last_iteration_launched = true;
    } else if (last_iteration_launched) {
      syncAndFinalizeBatch(prev_runner);
      last_iteration_launched = false;
    }
  }
}

InferEngine &InferEngine::getInstance() {
  static InferEngine instance;
  return instance;
}

void InferEngine::submitAsync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color) {
  impl_->submitAsync(node, board, player_color);
}

void InferEngine::evalSync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color) {
  impl_->evalSync(node, board, player_color);
}
