#include "config.hpp"
#include "mcts.hpp"
#include "mcts_profiler.hpp"
#include <charconv>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(MCTS_ENABLE_NVTX)
#include <cuda_profiler_api.h>
#endif

namespace {

struct BenchmarkOptions {
  int threads = 1;
  int simulations = 1000;
  int warmup_simulations = 100;
  std::string config_path;
};

int parse_integer(std::string_view text, const char *option) {
  int value = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    throw std::invalid_argument(std::string("Invalid integer for ") + option + ": " + std::string(text));
  }
  return value;
}

BenchmarkOptions parse_options(int argc, char **argv) {
  BenchmarkOptions options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view name(argv[i]);
    if (name == "--help") {
      std::cout << "Usage: profile_mcts [--threads N] [--sims M] [--warmup-sims W] [--config PATH]\n";
      std::exit(0);
    }
    if (i + 1 >= argc) {
      throw std::invalid_argument("Missing value for " + std::string(name));
    }
    const char *value_argument = argv[i + 1];
    ++i;
    if (name == "--config") {
      options.config_path = value_argument;
      continue;
    }
    const int value = parse_integer(value_argument, name.data());
    if (name == "--threads") {
      options.threads = value;
    } else if (name == "--sims") {
      options.simulations = value;
    } else if (name == "--warmup-sims") {
      options.warmup_simulations = value;
    } else {
      throw std::invalid_argument("Unknown option: " + std::string(name));
    }
  }
  if (options.threads <= 0 || options.simulations <= 0 || options.warmup_simulations < 0) {
    throw std::invalid_argument("--threads and --sims must be positive; --warmup-sims cannot be negative");
  }
  return options;
}

void run_search(int threads, int simulations) {
  Utils::Board board{};
  MCTS::MCTSAgent agent(board, Utils::BLACK, threads, simulations);
  agent.generate_next_move();
}

} // namespace

int main(int argc, char **argv) {
  try {
    const auto options = parse_options(argc, argv);
    if (!options.config_path.empty()) {
      Config::load(options.config_path);
    }

    std::cout << "Warmup: " << options.warmup_simulations << " simulations\n";
    run_search(options.threads, options.warmup_simulations);

    std::cout << "Measured search: " << options.simulations << " simulations\n";
    Utils::Board board{};
    MCTS::MCTSAgent measured_agent(board, Utils::BLACK, options.threads, options.simulations);
#if defined(MCTS_ENABLE_NVTX)
    const cudaError_t start_status = cudaProfilerStart();
    if (start_status != cudaSuccess) {
      throw std::runtime_error("cudaProfilerStart failed with status " +
                               std::to_string(static_cast<int>(start_status)));
    }
    try {
      measured_agent.generate_next_move();
    } catch (...) {
      cudaProfilerStop();
      throw;
    }
    const cudaError_t stop_status = cudaProfilerStop();
    if (stop_status != cudaSuccess) {
      throw std::runtime_error("cudaProfilerStop failed with status " +
                               std::to_string(static_cast<int>(stop_status)));
    }
#else
    measured_agent.generate_next_move();
#endif

    MCTS_PROFILE_PRINT_BATCHES();
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Profiling benchmark failed: " << error.what() << '\n';
    return 1;
  }
}
