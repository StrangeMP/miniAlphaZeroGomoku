#include "network.hpp"
#include "config.hpp"
#include "dispatcher.hpp"
#include "mcts_profiler.hpp"
#include "forbid.hpp"
#include <NvInfer.h>
#include <cstddef>
#include <cuda_runtime.h>
#include <fstream>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

static_assert(std::is_trivially_copyable_v<Network::BinaryInputUnit_T>);
static_assert(std::is_trivially_copyable_v<Network::GlobalInputUnit_T>);
static_assert(std::is_trivially_copyable_v<Network::PolicyOut_T>);
static_assert(std::is_trivially_copyable_v<Network::ValueOut_T>);

constexpr const char *kInputBinaryName = "input_spatial";
constexpr const char *kInputGlobalName = "input_global";
constexpr const char *kOutputPolicyName = "policy_logits";
constexpr const char *kOutputValueName = "value_logits";

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + " failed (" + std::to_string(static_cast<int>(status)) +
                             "): " + cudaGetErrorString(status));
  }
}

size_t dtype_size_bytes(nvinfer1::DataType dtype) {
  switch (dtype) {
    case nvinfer1::DataType::kFLOAT:
    case nvinfer1::DataType::kINT32:
      return 4;
    case nvinfer1::DataType::kHALF:
    case nvinfer1::DataType::kBF16:
      return 2;
    case nvinfer1::DataType::kINT8:
    case nvinfer1::DataType::kUINT8:
    case nvinfer1::DataType::kBOOL:
    case nvinfer1::DataType::kFP8:
      return 1;
    case nvinfer1::DataType::kINT64:
      return 8;
    default:
      return 0;
  }
}

std::string dims_to_string(const nvinfer1::Dims &dims) {
  std::string out = "(";
  for (int i = 0; i < dims.nbDims; ++i) {
    if (i > 0) {
      out += ", ";
    }
    out += std::to_string(dims.d[i]);
  }
  out += ")";
  return out;
}

class TrtLogger : public nvinfer1::ILogger {
  void log(Severity severity, const char *msg) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::println(stderr, "[TensorRT] {}", msg);
    }
  }
};

} // namespace

struct TensorRTRunner::Impl {
  // Declaration order matters: C++ destroys members in reverse order
  // (context -> engine -> runtime -> logger).
  TrtLogger logger;
  std::unique_ptr<nvinfer1::IRuntime> runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> engine;
  std::unique_ptr<nvinfer1::IExecutionContext> context;

  cudaStream_t stream = nullptr;

  // Pinned host buffers
  Network::BinaryInputUnit_T *h_binary = nullptr;
  Network::GlobalInputUnit_T *h_global = nullptr;
  Network::PolicyOut_T *h_policy = nullptr;
  Network::ValueOut_T *h_value = nullptr;

  // Device buffers
  void *d_binary = nullptr;
  void *d_global = nullptr;
  void *d_policy = nullptr;
  void *d_value = nullptr;

  int last_batch_size = -1;

  Impl() {
    try {
      init();
    } catch (...) {
      cleanup_cuda();
      throw;
    }
  }

  ~Impl() {
    cleanup_cuda();
    // context, engine, runtime are destroyed automatically in reverse order.
  }

  void cleanup_cuda() noexcept {
    if (stream) {
      cudaStreamSynchronize(stream);
    }
    if (d_binary) {
      cudaFree(d_binary);
      d_binary = nullptr;
    }
    if (d_global) {
      cudaFree(d_global);
      d_global = nullptr;
    }
    if (d_policy) {
      cudaFree(d_policy);
      d_policy = nullptr;
    }
    if (d_value) {
      cudaFree(d_value);
      d_value = nullptr;
    }
    if (h_binary) {
      cudaFreeHost(h_binary);
      h_binary = nullptr;
    }
    if (h_global) {
      cudaFreeHost(h_global);
      h_global = nullptr;
    }
    if (h_policy) {
      cudaFreeHost(h_policy);
      h_policy = nullptr;
    }
    if (h_value) {
      cudaFreeHost(h_value);
      h_value = nullptr;
    }
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  void set_shapes(int batch_size) {
    const nvinfer1::Dims4 bin_dims(batch_size, Network::IN_BIN_CHANNELS, Network::TENSOR_SIZE, Network::TENSOR_SIZE);
    const nvinfer1::Dims2 glob_dims(batch_size, Network::IN_GLOBAL_CHANNELS);

    if (!context->setInputShape(kInputBinaryName, bin_dims) || !context->setInputShape(kInputGlobalName, glob_dims)) {
      throw std::runtime_error("TensorRT rejected input shape for batch_size=" + std::to_string(batch_size));
    }
    if (!context->allInputDimensionsSpecified()) {
      throw std::runtime_error("TensorRT reports unspecified input dimensions for batch_size=" +
                               std::to_string(batch_size));
    }
    last_batch_size = batch_size;
  }

  void verify_tensor_meta(const char *name, nvinfer1::TensorIOMode expected_mode) const {
    if (engine->getTensorIOMode(name) != expected_mode) {
      throw std::runtime_error(std::string("TensorRT tensor missing or wrong IO mode: ") + name);
    }
    if (engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error(std::string("TensorRT tensor is not float32: ") + name);
    }
    if (engine->getTensorFormat(name) != nvinfer1::TensorFormat::kLINEAR) {
      throw std::runtime_error(std::string("TensorRT tensor format is not kLINEAR: ") + name);
    }
  }

  void verify_tensor_bytes(const char *name, size_t expected_bytes) const {
    const nvinfer1::Dims dims = context->getTensorShape(name);
    if (dims.nbDims <= 0) {
      throw std::runtime_error(std::string("Invalid resolved shape for tensor ") + name);
    }
    size_t elements = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
      if (dims.d[i] <= 0) {
        throw std::runtime_error(std::string("Unresolved dynamic dim in tensor ") + name + ": " +
                                 dims_to_string(dims));
      }
      elements *= static_cast<size_t>(dims.d[i]);
    }
    const size_t elem_bytes = dtype_size_bytes(engine->getTensorDataType(name));
    const size_t actual_bytes = elements * elem_bytes;
    if (actual_bytes != expected_bytes) {
      throw std::runtime_error(std::string("Byte-size mismatch for tensor ") + name + " with shape " +
                               dims_to_string(dims) + ": engine expects " + std::to_string(actual_bytes) +
                               " bytes, C++ buffer has " + std::to_string(expected_bytes) + " bytes");
    }
  }

  void verify_profile_batch_range(const char *name) const {
    if (engine->getNbOptimizationProfiles() <= 0) {
      return;
    }
    const auto min_dims = engine->getProfileShape(name, 0, nvinfer1::OptProfileSelector::kMIN);
    const auto max_dims = engine->getProfileShape(name, 0, nvinfer1::OptProfileSelector::kMAX);
    if (min_dims.nbDims > 0 && max_dims.nbDims > 0) {
      if (min_dims.d[0] > 1 || max_dims.d[0] < Config::MAX_BATCH_SIZE) {
        throw std::runtime_error(std::string("Engine optimization profile 0 for ") + name + " supports batch [" +
                                 std::to_string(min_dims.d[0]) + ", " + std::to_string(max_dims.d[0]) +
                                 "], but Config::MAX_BATCH_SIZE=" + std::to_string(Config::MAX_BATCH_SIZE));
      }
    }
  }

  void init() {
    runtime.reset(nvinfer1::createInferRuntime(logger));
    if (!runtime) {
      throw std::runtime_error("Failed to create TensorRT runtime");
    }

    std::ifstream engine_file(Config::ENGINE_PATH, std::ios::binary | std::ios::ate);
    if (!engine_file) {
      throw std::runtime_error("Could not open engine file: " + std::string(Config::ENGINE_PATH));
    }
    const auto file_size = engine_file.tellg();
    if (file_size <= 0) {
      throw std::runtime_error("Engine file is empty: " + std::string(Config::ENGINE_PATH));
    }
    std::vector<char> engine_data(static_cast<size_t>(file_size));
    engine_file.seekg(0, std::ios::beg);
    if (!engine_file.read(engine_data.data(), file_size)) {
      throw std::runtime_error("Failed to read engine file: " + std::string(Config::ENGINE_PATH));
    }

    engine.reset(runtime->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    if (!engine) {
      throw std::runtime_error("Failed to deserialize TensorRT engine");
    }

    context.reset(engine->createExecutionContext());
    if (!context) {
      throw std::runtime_error("Failed to create TensorRT execution context");
    }

    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");

    // Validate tensor metadata and profile batch range before allocating/running.
    verify_tensor_meta(kInputBinaryName, nvinfer1::TensorIOMode::kINPUT);
    verify_tensor_meta(kInputGlobalName, nvinfer1::TensorIOMode::kINPUT);
    verify_tensor_meta(kOutputPolicyName, nvinfer1::TensorIOMode::kOUTPUT);
    verify_tensor_meta(kOutputValueName, nvinfer1::TensorIOMode::kOUTPUT);
    verify_profile_batch_range(kInputBinaryName);
    verify_profile_batch_range(kInputGlobalName);

    // Validate resolved byte sizes at both min (1) and max (Config::MAX_BATCH_SIZE).
    for (int test_batch : {1, static_cast<int>(Config::MAX_BATCH_SIZE)}) {
      set_shapes(test_batch);
      verify_tensor_bytes(kInputBinaryName, static_cast<size_t>(test_batch) * sizeof(Network::BinaryInputUnit_T));
      verify_tensor_bytes(kInputGlobalName, static_cast<size_t>(test_batch) * sizeof(Network::GlobalInputUnit_T));
      verify_tensor_bytes(kOutputPolicyName, static_cast<size_t>(test_batch) * sizeof(Network::PolicyOut_T));
      verify_tensor_bytes(kOutputValueName, static_cast<size_t>(test_batch) * sizeof(Network::ValueOut_T));
    }

    // Allocate one set of pinned host buffers and device buffers for MAX_BATCH_SIZE.
    const size_t max_bin_bytes = Config::MAX_BATCH_SIZE * sizeof(Network::BinaryInputUnit_T);
    const size_t max_glob_bytes = Config::MAX_BATCH_SIZE * sizeof(Network::GlobalInputUnit_T);
    const size_t max_pol_bytes = Config::MAX_BATCH_SIZE * sizeof(Network::PolicyOut_T);
    const size_t max_val_bytes = Config::MAX_BATCH_SIZE * sizeof(Network::ValueOut_T);

    check_cuda(cudaMallocHost(&h_binary, max_bin_bytes), "cudaMallocHost(binary)");
    check_cuda(cudaMallocHost(&h_global, max_glob_bytes), "cudaMallocHost(global)");
    check_cuda(cudaMallocHost(&h_policy, max_pol_bytes), "cudaMallocHost(policy)");
    check_cuda(cudaMallocHost(&h_value, max_val_bytes), "cudaMallocHost(value)");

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
  }

  void execute(int batch_size) {
    if (batch_size <= 0 || batch_size > Config::MAX_BATCH_SIZE) {
      throw std::invalid_argument("Invalid inference batch_size=" + std::to_string(batch_size));
    }

    const size_t bin_bytes = static_cast<size_t>(batch_size) * sizeof(Network::BinaryInputUnit_T);
    const size_t glob_bytes = static_cast<size_t>(batch_size) * sizeof(Network::GlobalInputUnit_T);
    const size_t pol_bytes = static_cast<size_t>(batch_size) * sizeof(Network::PolicyOut_T);
    const size_t val_bytes = static_cast<size_t>(batch_size) * sizeof(Network::ValueOut_T);

    {
      MCTS_NVTX_SCOPE("CUDA H2D copies");
      check_cuda(cudaMemcpyAsync(d_binary, h_binary, bin_bytes, cudaMemcpyHostToDevice, stream),
                 "cudaMemcpyAsync(H2D binary)");
      check_cuda(cudaMemcpyAsync(d_global, h_global, glob_bytes, cudaMemcpyHostToDevice, stream),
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
      MCTS_NVTX_SCOPE("CUDA D2H copies and synchronize");
      check_cuda(cudaMemcpyAsync(h_policy, d_policy, pol_bytes, cudaMemcpyDeviceToHost, stream),
                 "cudaMemcpyAsync(D2H policy)");
      check_cuda(cudaMemcpyAsync(h_value, d_value, val_bytes, cudaMemcpyDeviceToHost, stream),
                 "cudaMemcpyAsync(D2H value)");

      check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }
  }
};

TensorRTRunner::TensorRTRunner() : impl_(std::make_unique<Impl>()) {}
TensorRTRunner::~TensorRTRunner() = default;

Network::BinaryInputUnit_T *TensorRTRunner::binary_input_buffer() noexcept { return impl_->h_binary; }
Network::GlobalInputUnit_T *TensorRTRunner::global_input_buffer() noexcept { return impl_->h_global; }
const Network::PolicyOut_T *TensorRTRunner::policy_output_buffer() const noexcept { return impl_->h_policy; }
const Network::ValueOut_T *TensorRTRunner::value_output_buffer() const noexcept { return impl_->h_value; }
void TensorRTRunner::execute(int batch_size) { impl_->execute(batch_size); }

Network::ResultPtr Network::evaluate(const Utils::Board &board, Utils::STONE_COLOR player) {
#if defined(MCTS_ENABLE_PROFILE) || defined(MCTS_ENABLE_NVTX)
  auto input = [&] {
    MCTS_NVTX_SCOPE("Network input encoding");
    MCTS_PROFILE_SCOPE(encoding_ns);
    return prepareInput(board, player);
  }();
#else
  auto input = prepareInput(board, player);
#endif
  auto &[binary_input, global_input] = input;
  auto future = InferenceDispatcher::getInstance().collect(binary_input, global_input);
  return future.get();
}

Network::InputUnit_T Network::prepareInput(const Matrix<Utils::STONE_COLOR, BOARD_SIZE, BOARD_SIZE> &board,
                                           Utils::STONE_COLOR player) {
  static constexpr auto get_input_template = []() {
    InputUnit_T input{};
    auto &[binary, global] = input;
    for (size_t r = 0; r < Config::BOARD_SIZE; ++r) {
      for (size_t c = 0; c < Config::BOARD_SIZE; ++c) {
        binary[0][r][c] = 1.0f;
      }
    }
    global[4] = 1.0f; // 有禁
    global[6] = 1.0f; // 使用禁手特征
    return input;
  };

  auto p_input = get_input_template();
  auto &[binary, global] = p_input;
  global[5] = player == Utils::BLACK ? -1.0f : 1.0f;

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

  return p_input;
}
