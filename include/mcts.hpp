#pragma once

#include "agent.hpp"
#include "config.hpp"
#include <memory>

namespace MCTS {
struct Node;
Node *global_dummy_node(Utils::STONE_COLOR color); // For network evaluation when no real node is available

// Multithreaded MCTS Agent with worker thread pool
class MCTSAgent : public Agent {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  // Constructor and destructor
  MCTSAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color,
            int num_threads = Config::THREAD_COUNT, int target_simulations = Config::MCTS_SIMULATIONS);
  ~MCTSAgent() override;

  // Agent interface methods
  const Utils::Board &last_move_board() const override;
  void apply_move(int move_idx) override;
  void generate_next_move() override;
  int next_move_idx() const override;
  float get_win_rate() const override;
  Utils::STONE_COLOR get_current_player() const override;

}; // MCTSAgent

} // namespace MCTS