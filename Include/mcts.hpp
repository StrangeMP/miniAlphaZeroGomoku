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

// Node evaluation states for handling thread collisions
enum class NodeState : int {
  UNEXPANDED = 0, // Leaf node, not yet selected for evaluation
  EXPANDING = 1,  // Currently being evaluated by a thread
  EXPANDED = 2    // Evaluation complete, network result available
};

// MCTS Node representing a game state
//
// PASS MOVE HANDLING:
// - Nodes can represent pass moves (prior_action_idx == Network::PASS_IDX)
// - Pass nodes inherit board state but represent opponent's turn
// - Two consecutive passes result in draw (detected in check_consecutive_passes)
// - Pass moves are stored in children[Network::PASS_IDX]
struct Node {
  static float C_PUCT;
  static constexpr float VIRTUAL_LOSS_VALUE = -1.0f;
  Node *parent;
  Utils::STONE_COLOR current_color;
  Utils::STONE_COLOR opponent_color;
  float prior_p;
  std::atomic<int> visit_count{0};
  std::atomic<float> value_sum{0.0f};
  std::atomic<NodeState> state{NodeState::UNEXPANDED};
  std::atomic<int> backup_factor{0};
  std::array<bool, Config::BOARD_SQUARES + 1> legal_moves; // +1 for pass move
  bool is_end_node = false;

  Utils::Board board_state;
  std::array<std::unique_ptr<Node>, Config::BOARD_SQUARES + 1> children; // +1 for pass move
  mutable std::mutex node_mutex;                                         // For protecting non-atomic operations

  int prior_action_idx;
  Network::ResultPtr network_result; // Contains both policy and value from network
  float end_node_value = 0.0f;       // Only used for terminal nodes (game ended)
  bool is_pass_move = false;         // True if this node represents a pass move

  // Constructor
  Node(Node *parent_, float prior, Utils::STONE_COLOR turn, const Utils::Board &current_board, int action_idx);

  // Helper methods to access policy and value
  const Network::PolicyOut_T &policy() const;
  float value() const;

  // State checking methods
  bool is_evaluated() const;
  bool is_expanding() const;
  bool is_unexpanded() const;

  // Node expansion and evaluation
  bool try_claim_for_expansion();
  void evaluate_with_network();

  // MCTS operations
  float score() const;
  std::pair<int, Node *> select_child() const;
  void apply_virtual_loss(int n);
  void backup_after_evaluation(float backup_value);
  void backup_end_node(float backup_value);

  // Game state checking
  std::pair<bool, float> check_consecutive_passes() const;

private:
  // {has_ended, game_result_if_end}
  std::pair<bool, float> ended() const;
};

// Multithreaded MCTS Agent with worker thread pool
//
// PASS MOVE HANDLING:
// - Pass moves are represented by action index Network::PASS_IDX (225 for 15x15 board)
// - Pass moves inherit the board state but switch player colors
// - Consecutive passes by both players result in a draw (game_result = 0.0)
// - Pass moves are always considered legal and included in action selection
class MCTSAgent : public Agent<MCTSAgent> {

private:
  std::unique_ptr<Node> last_root;
  std::unique_ptr<Node> *root_ptr;
  static constexpr float VIRTUAL_LOSS_VALUE = -0.1f;
  std::vector<std::unique_ptr<std::thread>> worker_threads;
  std::atomic<bool> stop_search{false};
  std::atomic<int> simulations_completed{0};
  int num_threads;
  int target_simulations;

  // Private helper methods
  void worker_loop();
  void run_single_simulation();
  Node &root_node();

public:
  // Constructor and destructor
  MCTSAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color, const GameSettings &settings);
  ~MCTSAgent();

  // Root node access
  const Node &root_node() const;

  // Agent interface methods
  const Utils::Board &last_move_board() const;
  Utils::STONE_COLOR get_current_player() const;
  float get_win_rate() const;
  void generate_next_move();

  // MCTS operations
  void run_mcts();
  int last_move_idx() const;
  int next_move_idx() const;
  void apply_move(int move_idx);
  void undo_last_move();

  // Helper methods
  bool is_pass_move(int move_idx) const;
  Utils::STONE_COLOR last_move_color() const;
  Utils::STONE_COLOR next_move_color() const;
  int get_simulations_completed() const;
  void set_num_threads(int new_num_threads);
}; // MCTSAgent

} // namespace MCTS