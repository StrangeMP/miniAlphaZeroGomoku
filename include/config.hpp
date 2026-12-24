#pragma once
#include <chrono>
#include <cstddef>
#include <string>

namespace Config {
// Compile-time structural constants (fixed board geometry & triple-buffer count).
inline constexpr int BOARD_SIZE = 15;
inline constexpr int BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE;
inline constexpr int NUM_BATCH_BUFFERS = 3;

// Runtime settings loaded from config.yaml (no rebuild required on edit).
struct Settings {
  std::string engine_path = "engine/engine_fp16_reduced_16-32_conv.trt";
  int max_batch_size = 8;
  int max_consecutive_collisions = 8;
  std::chrono::microseconds batch_timeout{500};

  std::string ai_name = "AI";
  std::string player_name = "Player";
  float c_puct = 1.0f;
  int thread_count = 4;
  int thinking_time_ms = 1000;
  int mcts_simulations = 800;
};

// Explicitly load settings from a YAML file (call before creating InferEngine/MCTSAgent).
void load(const std::string &path);

// Access the active runtime settings (auto-loads "config.yaml" on first call if load() wasn't called).
const Settings &get();

} // namespace Config
