#pragma once
#include <chrono>
#include <cstddef>
namespace Config {
inline constexpr int BOARD_SIZE = 15;
inline constexpr int BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE;

inline constexpr int MAX_BATCH_SIZE = 8;

inline const char *ENGINE_PATH = "engine/engine_fp16_reduced_16-32_conv.trt";

inline constexpr int NUM_BATCH_BUFFERS = 3;

inline constexpr auto BATCH_TIMEOUT = std::chrono::microseconds(500);

inline const char *AI_NAME = "AI";
inline const char *PLAYER_NAME = "Player";
inline constexpr float C_PUCT = 1.0f;
inline constexpr int THREAD_COUNT = 4;
inline constexpr int THINKING_TIME_MS = 1000;
inline constexpr int MCTS_SIMULATIONS = 800;
} // namespace Config