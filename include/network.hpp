#pragma once
#include "agent.hpp"
#include "compute.hpp"
#include "forbid.hpp"
#include "utils.hpp"
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace MCTS {
struct Node;
} // namespace MCTS

namespace Network {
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

using BinaryIn_T = Tensor<WEIGHT_T, IN_BIN_CHANNELS, TENSOR_SIZE, TENSOR_SIZE>;
using GlobalIn_T = Vec<WEIGHT_T, IN_GLOBAL_CHANNELS>;
using PolicyOut_T = Vec<float, BOARD_SIZE * BOARD_SIZE>;
using ValueOut_T = float;
using ResultType = std::pair<PolicyOut_T, ValueOut_T>;

class InferEngine {
  using Node = MCTS::Node;
  class Impl;

public:
  static InferEngine &getInstance();
  void acquirePermit();
  void releasePermit();
  void submitAsync(Node *node, const Utils::Board &board, Utils::STONE_COLOR player_color);
  void evalSync(const Utils::Board &board, Utils::STONE_COLOR player_color, PolicyOut_T &policy, ValueOut_T &value);
  void requestFlush();
  void drain();

private:
  InferEngine();
  ~InferEngine();

  InferEngine(const InferEngine &) = delete;
  InferEngine &operator=(const InferEngine &) = delete;
  InferEngine(InferEngine &&) = delete;
  InferEngine &operator=(InferEngine &&) = delete;

  std::unique_ptr<Impl> impl_;
};

class NetworkAgent : public Agent {
private:
  Utils::Board current_board;
  Utils::STONE_COLOR current_player;
  std::vector<int> move_history;
  int cached_next_move = -1;

public:
  NetworkAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color)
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
    ResultType result;
    auto &[policy, value] = result;
    InferEngine::getInstance().evalSync(current_board, current_player, policy, value);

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
    ResultType result;
    auto &[policy, value] = result;
    InferEngine::getInstance().evalSync(current_board, current_player, policy, value);
    return std::clamp((value + 1.0f) / 2.0f, 0.0f, 1.0f);
  }

  Utils::STONE_COLOR get_current_player() const override { return current_player; }
};

} // namespace Network

using Network::NetworkAgent;