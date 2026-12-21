#pragma once

#include "GameSettings.hpp"
#include "agent.hpp"
#include "config.hpp"
#include "network.hpp"
#include <array>
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace MCTS {
// Multithreaded MCTS Agent with worker thread pool
class MCTSAgent : public Agent {
  struct NodeStats;
  struct Node;
  friend struct MCTSNodeWrapper;

  std::unique_ptr<NodeStats> root_stats;
  std::unique_ptr<Node> root_ptr;
  Utils::Board root_board;
  std::vector<std::unique_ptr<std::thread>> worker_threads;
  std::atomic<bool> stop_search{false};
  std::atomic<int> simulations_started{0};
  std::atomic<int> simulations_completed{0};
  int num_threads;
  int target_simulations;

  // Private helper methods
  void worker_loop();
  void run_single_simulation(Utils::Board &thread_board);
  Node &root_node();

public:
  // Constructor and destructor
  MCTSAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color, const GameSettings &settings);
  ~MCTSAgent();

  // Root node access
  const Node &root_node() const;

  // Agent interface methods
  const Utils::Board &last_move_board() const override;
  Utils::STONE_COLOR get_current_player() const override;
  float get_win_rate() const override;
  void generate_next_move() override;

  // MCTS operations
  void run_mcts();
  int last_move_idx() const;
  int next_move_idx() const override;
  void apply_move(int move_idx) override;

  // Helper methods
  int get_simulations_completed() const { return simulations_completed.load(); }
  void set_num_threads(int new_num_threads) { num_threads = new_num_threads; }
}; // MCTSAgent

} // namespace MCTS