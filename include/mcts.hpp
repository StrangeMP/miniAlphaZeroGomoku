#pragma once

#include "agent.hpp"
#include "config.hpp"
#include <memory>

namespace MCTS {
struct Node;

// Multithreaded MCTS Agent with worker thread pool
class MCTSAgent : public Agent {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  // Constructor and destructor
  MCTSAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color,
            int num_threads = Config::get().thread_count,
            int target_simulations = Config::get().mcts_simulations);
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