#pragma once
#include <cstddef>
#include <chrono>
namespace Config {
inline constexpr int BOARD_SIZE = 15;
inline constexpr int BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE;

inline constexpr int MAX_BATCH_SIZE = 8;

inline const char *ENGINE_PATH = "engine/engine_fp16_reduced_16-32_conv.trt";

inline constexpr int NUM_BATCH_BUFFERS = 3;

inline constexpr auto BATCH_TIMEOUT_MS = std::chrono::milliseconds(10);
} // namespace Config