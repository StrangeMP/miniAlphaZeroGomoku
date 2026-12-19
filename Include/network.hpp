#pragma once
#include "GameSettings.hpp"
#include "agent.hpp"
#include "compute.hpp"
#include "forbid.hpp"
#include "utils.hpp"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

struct Network {
  using WEIGHT_T = float;
  static constexpr size_t BOARD_SIZE = 15;
  static constexpr size_t TENSOR_SIZE = 15;
  static constexpr size_t IN_BIN_CHANNELS = 22;
  static constexpr size_t IN_GLOBAL_CHANNELS = 39;
  /*
--- TensorRT Inference Results ---
Policy Logits:
  - Shape: (B, 1, 225)
  - DType: float32

Value Logits:
  - Shape: (B, 1)
  - DType: float32
  */

  using BinaryInputUnit_T = Tensor<WEIGHT_T, IN_BIN_CHANNELS, TENSOR_SIZE, TENSOR_SIZE>;
  using GlobalInputUnit_T = Vec<WEIGHT_T, IN_GLOBAL_CHANNELS>;
  using InputUnit_T = std::pair<BinaryInputUnit_T, GlobalInputUnit_T>;
  using PolicyOut_T = Vec<float, BOARD_SIZE * BOARD_SIZE>;
  using ValueOut_T = float;
  using ResultType = std::pair<PolicyOut_T, ValueOut_T>;
  using ResultPtr = std::unique_ptr<ResultType>;

  static ResultPtr evaluate(const Utils::Board &board, Utils::STONE_COLOR player);
  static InputUnit_T prepareInput(const Matrix<Utils::STONE_COLOR, BOARD_SIZE, BOARD_SIZE> &board,
                                  Utils::STONE_COLOR player);
};

// Owns a single TensorRT engine/context, one non-blocking CUDA stream,
// and one set of pinned host + device buffers sized for Config::MAX_BATCH_SIZE.
// Not thread-safe: owned and invoked exclusively by InferenceDispatcher's worker thread.
class TensorRTRunner {
public:
  TensorRTRunner();
  ~TensorRTRunner();

  TensorRTRunner(const TensorRTRunner &) = delete;
  TensorRTRunner &operator=(const TensorRTRunner &) = delete;
  TensorRTRunner(TensorRTRunner &&) = delete;
  TensorRTRunner &operator=(TensorRTRunner &&) = delete;

  Network::BinaryInputUnit_T *binary_input_buffer() noexcept;
  Network::GlobalInputUnit_T *global_input_buffer() noexcept;
  const Network::PolicyOut_T *policy_output_buffer() const noexcept;
  const Network::ValueOut_T *value_output_buffer() const noexcept;

  // Runs H2D -> enqueueV3 -> D2H -> cudaStreamSynchronize for [0, batch_size).
  void execute(int batch_size);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

class NetworkAgent : public Agent {
private:
  Utils::Board current_board;
  Utils::STONE_COLOR current_player;
  std::vector<int> move_history;
  int cached_next_move = -1;

public:
  NetworkAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color, const GameSettings &settings)
      : current_board(initial_board), current_player(player_color) {}

  const Utils::Board &last_move_board() const override { return current_board; }

  void apply_move(int move_idx) override {
    auto [r, c] = Utils::index_to_coordinate(move_idx);
    current_board[r][c] = current_player;
    current_player = (current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK);
    move_history.push_back(move_idx);
    cached_next_move = -1;
  }

  void undo_last_move() {
    if (move_history.empty())
      return;

    int last_move = move_history.back();
    move_history.pop_back();

    auto [r, c] = Utils::index_to_coordinate(last_move);
    current_board[r][c] = Utils::EMPTY;

    current_player = (current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK);
    cached_next_move = -1;
  }

  void generate_next_move() override {
    auto result = Network::evaluate(current_board, current_player);
    auto &[policy, value] = *result;

    float best_value = -std::numeric_limits<float>::infinity();
    int best_move = -1;
    ForbidChecker f(current_board);
    for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
      auto [r, c] = Utils::index_to_coordinate(i);
      if (current_board[r][c] == Utils::EMPTY) {
        if (current_player == Utils::BLACK && f.isForbidden(r, c)) {
          continue;
        }
        if (policy[i] > best_value) {
          best_value = policy[i];
          best_move = i;
        }
      }
    }

    cached_next_move = best_move;
  }

  int next_move_idx() const override { return cached_next_move; }

  float get_win_rate() const override {
    auto result = Network::evaluate(current_board, current_player);
    return std::clamp((result->second + 1.0f) / 2.0f, 0.0f, 1.0f);
  }

  Utils::STONE_COLOR get_current_player() const override { return current_player; }
};
