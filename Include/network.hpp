#pragma once
#include "GameSettings.hpp"
#include "agent.hpp"
#include "compute.hpp"
#include "forbid.hpp"
#include "utils.hpp"
#include <cstddef>
#include <cuda_runtime.h>
#include <limits>
#include <utility>
#include <vector>

struct Network {
  using WEIGHT_T = float;
  static constexpr size_t BOARD_SIZE = 15;
  static constexpr size_t TENSOR_SIZE = 15;
  static constexpr size_t IN_BIN_CHANNELS = 22;
  static constexpr size_t IN_GLOBAL_CHANNELS = 39;
  static constexpr size_t PASS_IDX = BOARD_SIZE * BOARD_SIZE; // 225
  /*
--- TensorRT Inference Results ---
Policy Logits:
  - Shape: (1, 1, 362)
  - DType: float32
  - Size (total elements): 362

Value Logits:
  - Shape: (1, 1)
  - DType: float32
  - Size (total elements): 1
  */

  //
  using BinaryInputUnit_T = Tensor<WEIGHT_T, IN_BIN_CHANNELS, TENSOR_SIZE, TENSOR_SIZE>;
  using GlobalInputUnit_T = Vec<WEIGHT_T, IN_GLOBAL_CHANNELS>;
  using InputUnit_T = std::pair<BinaryInputUnit_T, GlobalInputUnit_T>;
  using PolicyOut_T = Vec<float, BOARD_SIZE * BOARD_SIZE + 1>;
  using ValueOut_T = float;
  using ResultType = std::pair<PolicyOut_T, ValueOut_T>;
  using ResultPtr = std::unique_ptr<ResultType>;

  static void feed(void *d_binary_input, void *d_global_input, void *d_policy_output, void *d_value_output,
                   int batch_size, cudaStream_t stream);
  static ResultPtr evaluate(const Utils::Board &board, Utils::STONE_COLOR player);

  // private:
  static InputUnit_T prepareInput(const Matrix<Utils::STONE_COLOR, BOARD_SIZE, BOARD_SIZE> &board,
                                  Utils::STONE_COLOR player);
};

class NetworkAgent : public Agent<NetworkAgent> {
private:
  Utils::Board current_board;
  Utils::STONE_COLOR current_player;
  std::vector<int> move_history;
  int cached_next_move = -1;  // Store the generated move

public:
  NetworkAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color, const GameSettings &settings)
      : current_board(initial_board), current_player(player_color) {}

  const Utils::Board &last_move_board() const { return current_board; }

  void apply_move(int move_idx) {
    if (move_idx == Network::PASS_IDX) {
      // Pass move - just switch players
      current_player = (current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK);
    } else {
      // Regular move
      auto [r, c] = Utils::index_to_coordinate(move_idx);
      current_board[r][c] = current_player;
      current_player = (current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK);
    }
    move_history.push_back(move_idx);
    cached_next_move = -1;  // Invalidate cached move
  }

  void undo_last_move() {
    if (move_history.empty())
      return;

    int last_move = move_history.back();
    move_history.pop_back();

    if (last_move != Network::PASS_IDX) {
      auto [r, c] = Utils::index_to_coordinate(last_move);
      current_board[r][c] = Utils::EMPTY;
    }

    current_player = (current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK);
    cached_next_move = -1;  // Invalidate cached move
  }

  void generate_next_move() {
    // Get network evaluation
    auto result = Network::evaluate(current_board, current_player);
    auto &[policy, value] = *result;

    // Find best legal move
    float best_value = -std::numeric_limits<float>::infinity();
    int best_move = Network::PASS_IDX; // Default to pass
    ForbidChecker f(current_board);
    // Check regular moves
    for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
      auto [r, c] = Utils::index_to_coordinate(i);
      if (current_board[r][c] == Utils::EMPTY) {
        // Check if move is legal for black (forbidden points)
        if (current_player == Utils::BLACK) {
          if (f.isForbidden(r, c)) {
            continue;
          }
        }

        if (policy[i] > best_value) {
          best_value = policy[i];
          best_move = i;
        }
      }
    }

    // Check pass move
    if (policy[Network::PASS_IDX] > best_value) {
      best_move = Network::PASS_IDX;
    }

    cached_next_move = best_move;
  }

  int next_move_idx() const {
    return cached_next_move;
  }

  float get_win_rate() {
    auto result = Network::evaluate(current_board, current_player);
    return result->second;
  }

  Utils::STONE_COLOR get_current_player() const { return current_player; }
};