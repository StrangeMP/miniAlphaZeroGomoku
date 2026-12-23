#include "mcts.hpp"
#include "config.hpp"
#include "forbid.hpp"
#include "mcts_profiler.hpp"
#include "network.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace MCTS {

struct NodeStats {
  enum class EXPANSION : uint32_t { UNEXPANDED = 0, EXPANDING = 1, EXPANDED = 2, END_NODE = 3 };
  struct BackupFactors {
    uint32_t collisions = 0;
    EXPANSION expansion : 2;
  };
  struct Metrics {
    uint32_t visit_count = 0;
    float value_sum = 0.0f;
  };

  std::atomic<BackupFactors> backup_factors{};
  std::atomic<Metrics> metrics{};
  static_assert(std::atomic<BackupFactors>::is_always_lock_free);
  static_assert(std::atomic<Metrics>::is_always_lock_free);

  NodeStats() { backup_factors.store({0, EXPANSION::UNEXPANDED}, std::memory_order_relaxed); }

  void record_construction_collision() {
    auto old_bfs = backup_factors.load(std::memory_order::relaxed);
    BackupFactors new_bfs;
    do {
      new_bfs = {old_bfs.collisions + 1U, old_bfs.expansion};
      if (backup_factors.compare_exchange_weak(old_bfs, new_bfs, std::memory_order::relaxed,
                                               std::memory_order::relaxed))
        break;
      MCTS_PROFILE_INCREMENT(backup_factors_cas_retries);
    } while (true);
    MCTS_PROFILE_INCREMENT(backup_factors_cas_updates);
    MCTS_PROFILE_INCREMENT(collisions);

    Metrics old_metrics = metrics.load(std::memory_order::relaxed);
    Metrics new_metrics;
    do {
      new_metrics = {old_metrics.visit_count + 1U, old_metrics.value_sum + 1.0f};
    } while (!metrics.compare_exchange_weak(old_metrics, new_metrics, std::memory_order::relaxed,
                                            std::memory_order::relaxed) &&
             MCTS_PROFILE_CAS_RETRY(metrics_cas_retries));
    MCTS_PROFILE_INCREMENT(metrics_cas_updates);
  }

  uint32_t take_collisions() {
    auto old_bfs = backup_factors.load(std::memory_order::relaxed);
    if (old_bfs.collisions == 0)
      return 0;
    BackupFactors cleared;
    do {
      cleared = {0, old_bfs.expansion};
      if (backup_factors.compare_exchange_weak(old_bfs, cleared, std::memory_order::relaxed,
                                               std::memory_order::relaxed))
        break;
      MCTS_PROFILE_INCREMENT(backup_factors_cas_retries);
    } while (true);
    MCTS_PROFILE_INCREMENT(backup_factors_cas_updates);
    return old_bfs.collisions;
  }

  void set_expansion(EXPANSION expansion) {
    auto old_bfs = backup_factors.load(std::memory_order::relaxed);
    BackupFactors new_bfs;
    do {
      new_bfs = {old_bfs.collisions, expansion};
    } while (!backup_factors.compare_exchange_weak(old_bfs, new_bfs, std::memory_order::relaxed,
                                                   std::memory_order::relaxed));
  }
};

struct Node {
  using EXPANSION = NodeStats::EXPANSION;
  using BackupFactors = NodeStats::BackupFactors;
  using Metrics = NodeStats::Metrics;

  static constexpr float C_PUCT = Config::C_PUCT;
  static constexpr float VIRTUAL_LOSS_VALUE = 1.0f;
  Node *parent;
  Utils::STONE_COLOR current_color;
  Utils::STONE_COLOR opponent_color;
  float prior_p;
  int prior_action_idx;

  NodeStats *stats;
  Network::ResultType network_result; // Contains both policy and value from network

  bool is_end_node_ = false;
  std::array<bool, Config::BOARD_SQUARES> legal_moves;

  class ChildSlots {
    enum SlotState : uint8_t { Empty = 0, Constructing = 1, Constructed = 2 };
    static constexpr uint32_t CLOSED = 1U << 31;
    static constexpr uint32_t ACTIVE_MASK = ~CLOSED;
    struct Slot {
      std::atomic<SlotState> flag = Empty;
      NodeStats stats;
      std::atomic<uint32_t> collision_registrations{0};
      std::unique_ptr<Node> item;
    };
    std::array<Slot, Config::BOARD_SQUARES> arr;

  public:
    Node *get(size_t idx) const {
      const auto &slot = arr[idx];
      const auto state = slot.flag.load(std::memory_order::acquire);
      return state == Constructed ? slot.item.get() : nullptr;
    }

    Node *operator[](size_t idx) const { return get(idx); }

    std::unique_ptr<Node> take(size_t idx, NodeStats &root_stats) {
      auto &slot = arr[idx];
      auto state = slot.flag.load(std::memory_order::acquire);
      while (state == Constructing) {
        slot.flag.wait(Constructing, std::memory_order::relaxed);
        state = slot.flag.load(std::memory_order::acquire);
      }
      if (state != Constructed) [[unlikely]] {
        throw std::logic_error("Cannot take an unconstructed MCTS child");
      }
      root_stats.backup_factors.store(slot.stats.backup_factors.load(std::memory_order::relaxed),
                                      std::memory_order::relaxed);
      root_stats.metrics.store(slot.stats.metrics.load(std::memory_order::relaxed), std::memory_order::relaxed);
      slot.item->stats = &root_stats;
      return std::move(slot.item);
    }

    Node *try_construct_at(size_t idx, Node *parent_, float prior, Utils::STONE_COLOR turn, int action_idx,
                           const Utils::Board &current_board) {
      MCTS_PROFILE_SCOPE(child_construct_ns);
      MCTS_NVTX_SCOPE("MCTS child construction");
      auto &slot = arr[idx];
      SlotState ss = Empty;
      if (slot.flag.compare_exchange_strong(ss, Constructing, std::memory_order::relaxed, std::memory_order::acquire)) {
        slot.item = std::make_unique<Node>(&slot.stats, parent_, prior, turn, action_idx);
        MCTS_PROFILE_INCREMENT(nodes_allocated);
        slot.item->initialize(current_board);
        // Freeze collision registration before publishing the initialized slot.
        auto registrations = slot.collision_registrations.fetch_or(CLOSED, std::memory_order::acquire) | CLOSED;
        while ((registrations & ACTIVE_MASK) != 0) {
          slot.collision_registrations.wait(registrations, std::memory_order::relaxed);
          registrations = slot.collision_registrations.load(std::memory_order::acquire);
        }
        // the construction is sequenced before the following release store,
        // which issues the valid state of the node to other threads
        // release synchronizes with other threads' get() and failed try_construct_at()
        slot.flag.store(Constructed, std::memory_order::release);
        slot.flag.notify_all(); // notify waiting threads that the node is constructed
        return slot.item.get();
      } else if (ss == Constructed) {
        return slot.item.get();
      } else { // Another thread is constructing
        auto registrations = slot.collision_registrations.load(std::memory_order::relaxed);
        while ((registrations & CLOSED) == 0) {
          if (slot.collision_registrations.compare_exchange_weak(
                  registrations, registrations + 1U, std::memory_order::relaxed, std::memory_order::relaxed)) {
            slot.stats.record_construction_collision();
            const auto remaining = slot.collision_registrations.fetch_sub(1U, std::memory_order::release) - 1U;
            if ((remaining & ACTIVE_MASK) == 0)
              slot.collision_registrations.notify_all();
            return nullptr;
          }
        }
        MCTS_PROFILE_INCREMENT(slot_wait_count);
        MCTS_PROFILE_SCOPE(slot_wait_ns);
        auto state = slot.flag.load(std::memory_order::acquire);
        while (state != Constructed) {
          slot.flag.wait(state, std::memory_order::relaxed);
          state = slot.flag.load(std::memory_order::acquire);
        }
        return slot.item.get();
      }
    }
  };
  ChildSlots children;
  float end_node_value = 0.0f; // Only used for terminal nodes (game ended)

public:
  Node(NodeStats *stats_, Node *parent_, float prior, Utils::STONE_COLOR turn, int action_idx);
  void initialize(const Utils::Board &board);

  // Helper methods to access policy and value
  const Network::PolicyOut_T &policy() const;
  float value() const;

  // State checking methods
  bool is_end_node() const;

  // Node expansion and evaluation
  void submit_eval_request(const Utils::Board &board);
  void evaluate_sync(const Utils::Board &board);

  // MCTS operations
  float score() const;
  std::pair<int, Node *> select_child() const;

private:
  // Game state checking
  std::pair<bool, float> check_ended(const Utils::Board &board) const;
};

struct MCTSAgent::Impl {
  enum class WorkState { Paused, Running, Stopped };

  std::unique_ptr<NodeStats> root_stats;
  std::unique_ptr<Node> root_ptr;
  Utils::Board root_board;
  std::atomic<int> simulations_completed{0};
  int target_simulations;
  std::atomic<WorkState> work_state = WorkState::Paused;
  std::array<std::thread, Config::THREAD_COUNT> worker_threads;

  Impl(const Utils::Board &initial_board, Utils::STONE_COLOR player_color, int num_threads, int target_simulations);
  ~Impl();

  // Root node access
  Node &root_node();
  const Node &root_node() const;

  // Agent interface implementations
  const Utils::Board &last_move_board() const;
  void apply_move(int move_idx);
  void generate_next_move();
  int next_move_idx() const;
  float get_win_rate() const;
  Utils::STONE_COLOR get_current_player() const;

  // MCTS operations
  void run_mcts();
  void worker_loop();
  void run_single_simulation(Utils::Board &thread_board);
  int last_move_idx() const;
};

using enum Node::EXPANSION;

// Node implementations

Node::Node(NodeStats *stats_, Node *parent_, float prior, Utils::STONE_COLOR turn, int action_idx)
    : parent(parent_), current_color(turn), opponent_color(turn == Utils::BLACK ? Utils::WHITE : Utils::BLACK),
      prior_p(prior), prior_action_idx(action_idx), stats(stats_) {
  is_end_node_ = false;
  end_node_value = 0.0f;
}

Node *global_dummy_node(Utils::STONE_COLOR color) {
  static std::mutex dummy_mutex;
  static Node dummy_node(nullptr, nullptr, 0.0f, Utils::BLACK, -1);
  std::lock_guard lock(dummy_mutex);
  dummy_node.current_color = color;
  dummy_node.opponent_color = (color == Utils::BLACK ? Utils::WHITE : Utils::BLACK);
  return &dummy_node;
}

void Node::initialize(const Utils::Board &board) {
  MCTS_PROFILE_SCOPE(node_init_ns);
  MCTS_NVTX_SCOPE("MCTS node initialization");
  bool game_ended = false;
  float game_result = 0.0f;
  if (prior_action_idx != -1)
    std::tie(game_ended, game_result) = check_ended(board);

  std::optional<ForbidChecker> forbid_checker;
  if (current_color == Utils::BLACK) {
    forbid_checker.emplace(board);
  }

  int legal_count = 0;
  int empty_count = 0;
  for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
    auto [r, c] = Utils::index_to_coordinate(i);
    bool legal = board[r][c] == Utils::EMPTY;
    empty_count += legal;
    if (legal && forbid_checker && forbid_checker->isForbidden(i)) {
      legal = false;
    }
    legal_moves[i] = legal;
    legal_count += legal;
  }

  bool board_full = empty_count == 0;
  if (!game_ended && legal_count == 0) {
    game_ended = true;
    game_result = board_full ? 0.0f : -1.0f;
  }

  if (game_ended) {
    is_end_node_ = true;
    end_node_value = game_result;
    stats->set_expansion(EXPANSION::END_NODE);
    // No network result needed for terminal nodes
  } else {
    // CRITICAL: Don't evaluate immediately to fix virtual loss timing
    // Network evaluation will happen AFTER virtual loss is applied
    is_end_node_ = false;
    end_node_value = 0.0f;
    stats->set_expansion(EXPANSION::UNEXPANDED);
    // network_result will be set during evaluation
  }
}

bool Node::is_end_node() const { return is_end_node_; }

// Helper methods to access policy and value
const Network::PolicyOut_T &Node::policy() const {
  // policy() is only called by select_child() on a non-end node that has been evaluated, so network_result must be
  // valid
  return network_result.first;
}

float Node::value() const {
  if (is_end_node()) {
    return end_node_value;
  }
  // value() is only called by backup_from() on a evaluated node, so network_result must be valid
  return network_result.second;
}

void Node::submit_eval_request(const Utils::Board &board) {
  // Submit the evaluation request to the network
  Network::InferEngine::getInstance().submitAsync(this, board, this->current_color);
}

float Node::score() const {
  if (parent == nullptr) [[unlikely]] {
    throw std::runtime_error("Calling score() on root node");
  }
  auto [visit_count, value_sum] = stats->metrics.load(std::memory_order_relaxed);
  auto [parent_visit_count, _] = parent->stats->metrics.load(std::memory_order_relaxed);
  // Values are stored from this node's perspective; selection uses the parent's perspective.
  float q = (visit_count == 0) ? 0.0f : -value_sum / static_cast<float>(visit_count);
  float u = C_PUCT * prior_p * std::sqrt(static_cast<float>(parent_visit_count)) / (1.0f + visit_count);
  return q + u;
}

std::pair<int, Node *> Node::select_child() const {
  MCTS_PROFILE_SCOPE(select_ns);
  MCTS_NVTX_SCOPE("MCTS select_child");
  Node *best_child = nullptr;
  int best_action_idx = -1;
  float max_score = -std::numeric_limits<float>::infinity();
  int current_node_total_visits = stats->metrics.load(std::memory_order_relaxed).visit_count;

  // Check regular moves
  for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
    if (!legal_moves[i])
      continue;

    auto child_ptr = children.get(i);
    float score = (child_ptr != nullptr)
                      ? child_ptr->score()
                      : C_PUCT * policy()[i] * std::sqrt(static_cast<float>(current_node_total_visits));

    if (score > max_score) {
      max_score = score;
      best_child = child_ptr;
      best_action_idx = i;
    }
  }

  return {best_action_idx, best_child};
}

// Private method: check if game has ended
std::pair<bool, float> Node::check_ended(const Utils::Board &board) const {
  const int B_SIZE = Config::BOARD_SIZE;
  const auto [R, C] = Utils::index_to_coordinate(prior_action_idx);
  static constexpr int STONES_TO_WIN = 5;
  // 方向：水平、垂直、对角线 (左上到右下)、反对角线 (右上到左下)
  const int dr[] = {0, 1, 1, 1};  // 行增量
  const int dc[] = {1, 0, 1, -1}; // 列增量

  for (int i = 0; i < 4; ++i) { // 遍历 4 个方向
    int count = 1;              // 计算刚落下的棋子

    // 检查正方向
    for (int k = 1; k < STONES_TO_WIN; ++k) {
      int nr = R + k * dr[i];
      int nc = C + k * dc[i];
      if (nr >= 0 && nr < B_SIZE && nc >= 0 && nc < B_SIZE && board[nr][nc] == opponent_color) {
        count++;
      } else {
        break;
      }
    }

    // 检查负方向
    for (int k = 1; k < STONES_TO_WIN; ++k) {
      int nr = R - k * dr[i];
      int nc = C - k * dc[i];
      if (nr >= 0 && nr < B_SIZE && nc >= 0 && nc < B_SIZE && board[nr][nc] == opponent_color) {
        count++;
      } else {
        break;
      }
    }

    if (count >= STONES_TO_WIN) {
      return {true, -1.0f}; // last_player_color 获胜
    }
  }

  // 检查是否平局 (棋盘已满)
  bool board_full = true;
  for (int r = 0; r < B_SIZE; ++r) {
    for (int c = 0; c < B_SIZE; ++c) {
      if (board[r][c] == Utils::EMPTY) {
        board_full = false;
        break;
      }
    }
    if (!board_full) {
      break;
    }
  }

  if (board_full) {
    return {true, 0.0f}; // 平局
  }

  // 游戏未结束
  return {false, {}};
}

namespace {
void apply_virtual_loss(Node *node) {
  using Metrics = Node::Metrics;
  Metrics old_metrics = node->stats->metrics.load(std::memory_order::relaxed);
  Metrics new_metrics;
  do {
    new_metrics = {old_metrics.visit_count + 1U, old_metrics.value_sum + Node::VIRTUAL_LOSS_VALUE};
  } while (!node->stats->metrics.compare_exchange_weak(old_metrics, new_metrics, //
                                                       std::memory_order::relaxed, std::memory_order::relaxed) &&
           MCTS_PROFILE_CAS_RETRY(metrics_cas_retries));
  MCTS_PROFILE_INCREMENT(metrics_cas_updates);
}

template <bool from_end_node> void backup_from(Node *node) {
  MCTS_PROFILE_SCOPE(backup_ns);
  MCTS_NVTX_SCOPE("MCTS backup");
  Node *current = node;
  auto backup_value = node->value();
  auto collisions = from_end_node ? node->stats->take_collisions()
                                  : node->stats->backup_factors.load(std::memory_order::relaxed).collisions;
  // Replace this evaluation's virtual loss and remove losses from colliding paths.
  float virtual_loss_count = static_cast<float>(collisions) + 1.0f;
  float delta_value[2] = {
      backup_value - Node::VIRTUAL_LOSS_VALUE * virtual_loss_count, // perspective of this node
      -backup_value - Node::VIRTUAL_LOSS_VALUE * virtual_loss_count // perspective of parent node
  };
  uint32_t collision_visits = collisions;

  for (int i = 0; current != nullptr; i = (i + 1) % 2, current = current->parent) {
    auto old_metrics = current->stats->metrics.load(std::memory_order::relaxed);
    Node::Metrics new_metrics;
    do {
      new_metrics = {old_metrics.visit_count - collision_visits, old_metrics.value_sum + delta_value[i]};
    } while (!current->stats->metrics.compare_exchange_weak(old_metrics, new_metrics, //
                                                            std::memory_order::relaxed, std::memory_order::relaxed) &&
             MCTS_PROFILE_CAS_RETRY(metrics_cas_retries));
    MCTS_PROFILE_INCREMENT(metrics_cas_updates);
  }
}
} // namespace

void NodePostEvalCallback(Node *node, const Network::PolicyOut_T &policy, const Network::ValueOut_T value) {
  using EXPANSION = Node::EXPANSION;
  using BF = Node::BackupFactors;
  node->network_result = {policy, value};
  auto bfs = node->stats->backup_factors.load(std::memory_order::relaxed);
  while (true) {
    assert(bfs.expansion == EXPANSION::EXPANDING);
    BF expanded{bfs.collisions, EXPANSION::EXPANDED};
    if (node->stats->backup_factors.compare_exchange_weak(bfs, expanded, std::memory_order::acq_rel,
                                                          std::memory_order::relaxed)) {
      MCTS_PROFILE_INCREMENT(backup_factors_cas_updates);
      break;
    }
    MCTS_PROFILE_INCREMENT(backup_factors_cas_retries);
  }

  backup_from<false>(node);
}

namespace {
void backup_from_end_node(Node *node) { backup_from<true>(node); }

Node::EXPANSION acquire_for_expansion(Node *node) {
  if (node->is_end_node()) {
    return END_NODE;
  }
  using BF = Node::BackupFactors;
  BF old_bfs =
      node->stats->backup_factors.load(std::memory_order::acquire); // See below for reasoning about acquire semantics
  while (true) {
    switch (old_bfs.expansion) {
      case UNEXPANDED: {
        BF new_bfs{old_bfs.collisions, EXPANDING};
        if (node->stats->backup_factors.compare_exchange_strong(
                old_bfs, new_bfs,
                // If successful, synchronization is deferred to evaluate_with_network()'s release store.
                // If failed, it is possible that another thread finished evaluation and released the network result
                // while this CAS was in progress. In that case, the acquire semantics here will synchronize with the
                // release store in evaluate_with_network(), ensuring that the thread sees the network result.
                std::memory_order::relaxed, std::memory_order::acquire)) {
          MCTS_PROFILE_INCREMENT(backup_factors_cas_updates);
          return UNEXPANDED;
        }
        MCTS_PROFILE_INCREMENT(backup_factors_cas_retries);
        break;
      }
      case EXPANDING: {
        BF new_bfs{old_bfs.collisions + 1U, EXPANDING};
        if (node->stats->backup_factors.compare_exchange_strong(
                old_bfs, new_bfs,
                // If successful, this thread is leaving the current leaf, because it applies virtual loss with relaxed
                // semantics, it must release all previous writes to make its updates to ancestor nodes along the path
                // visible to other threads. Reasoning for using acquire for failed CAS is the same as above.
                std::memory_order::release, std::memory_order::acquire)) {
          MCTS_PROFILE_INCREMENT(backup_factors_cas_updates);
          return EXPANDING;
        }
        MCTS_PROFILE_INCREMENT(backup_factors_cas_retries);
        break;
      }
      default:
        return old_bfs.expansion;
    }
  }
}

bool try_simulate(Node *node, Utils::Board &thread_board) {
  MCTS_PROFILE_SCOPE(try_simulate_total_ns);
  MCTS_NVTX_SCOPE("MCTS try_simulate");
  while (true) {
    apply_virtual_loss(node);
    switch (acquire_for_expansion(node)) {
      case UNEXPANDED:
        node->submit_eval_request(thread_board);
        return true;
      case EXPANDING:
        MCTS_PROFILE_INCREMENT(collisions);
        return false;
      case EXPANDED: {
        MCTS_PROFILE_INCREMENT(total_descents);
        auto [best_action_idx, next_node] = node->select_child();
        if (best_action_idx < 0) [[unlikely]] {
          throw std::logic_error("Expanded MCTS node has no legal moves");
        }
        auto [r, c] = Utils::index_to_coordinate(best_action_idx);
        thread_board[r][c] = node->current_color;
        if (next_node == nullptr) {
          auto child_ptr = node->children.get(best_action_idx);
          if (child_ptr == nullptr) {
            child_ptr = node->children.try_construct_at(best_action_idx, node, node->policy()[best_action_idx],
                                                        node->opponent_color, best_action_idx, thread_board);
          }
          if (child_ptr == nullptr)
            return false;
          next_node = child_ptr;
        }
        node = next_node;
        break;
      }
      case END_NODE:
        MCTS_PROFILE_INCREMENT(end_node_hits);
        backup_from_end_node(node);
        return true;
    }
  }
}

} // namespace

// MCTSAgent::Impl implementations

MCTSAgent::Impl::Impl(const Utils::Board &initial_board, Utils::STONE_COLOR player_color, int num_threads,
                      int target_simulations)
    : root_stats(std::make_unique<NodeStats>()),
      root_ptr(std::make_unique<Node>(root_stats.get(), nullptr, 1.0f, player_color, -1)), root_board(initial_board),
      target_simulations(target_simulations), work_state(WorkState::Paused) {
  // Root node should be evaluated immediately (no race condition for root)
  auto &root = root_node();
  root.initialize(root_board);
  if (!root.is_end_node()) {
    root.stats->backup_factors.store({0, EXPANDING});
    root.evaluate_sync(root_board);
  }
  for (auto &thread : worker_threads) {
    thread = std::thread(&MCTSAgent::Impl::worker_loop, this);
  }
}

MCTSAgent::Impl::~Impl() {
  work_state.store(WorkState::Stopped, std::memory_order::relaxed);
  work_state.notify_all();
  for (auto &thread : worker_threads) {
    if (thread.joinable()) {
      thread.join();
    }
  }
}

Node &MCTSAgent::Impl::root_node() { return *root_ptr; }

const Node &MCTSAgent::Impl::root_node() const { return *root_ptr; }

const Utils::Board &MCTSAgent::Impl::last_move_board() const { return root_board; }

Utils::STONE_COLOR MCTSAgent::Impl::get_current_player() const { return root_node().current_color; }

float MCTSAgent::Impl::get_win_rate() const {
  auto &root = root_node();
  if (root.is_end_node()) {
    return std::clamp((root.value() + 1.0f) / 2.0f, 0.0f, 1.0f);
  }
  auto [visit_count, value_sum] = root.stats->metrics.load();
  if (visit_count == 0) {
    return std::clamp((root.value() + 1.0f) / 2.0f, 0.0f, 1.0f);
  }
  return std::clamp((value_sum / visit_count + 1.0f) / 2.0f, 0.0f, 1.0f);
}

void MCTSAgent::Impl::generate_next_move() { run_mcts(); }

void MCTSAgent::Impl::run_single_simulation(Utils::Board &thread_board) {
  Node *node = &root_node();
  while (true) {
    thread_board = root_board;
    if (try_simulate(node, thread_board)) {
      return;
    }
  }
}

void MCTSAgent::Impl::worker_loop() {
  MCTS_PROFILE_WORKER_SCOPE();
  Utils::Board thread_board = root_board;
  while (true) {
    work_state.wait(WorkState::Paused, std::memory_order::relaxed);
    if (work_state.load(std::memory_order::relaxed) == WorkState::Stopped) {
      break;
    }
    run_single_simulation(thread_board);
    auto count = simulations_completed.fetch_add(1, std::memory_order::relaxed) + 1;
    MCTS_PROFILE_INCREMENT(simulations);
    if (count >= target_simulations) {
      WorkState expected = WorkState::Running;
      if (work_state.compare_exchange_strong(expected, WorkState::Paused, //
                                             std::memory_order::relaxed, std::memory_order::relaxed)) {
        work_state.notify_all();
      }
    }
  }
}

void MCTSAgent::Impl::run_mcts() {
#if defined(MCTS_ENABLE_PROFILE)
  MCTSProfiler::ProfileAggregator::instance().reset();
#endif
  simulations_completed.store(0, std::memory_order::relaxed);
  work_state.store(WorkState::Running, std::memory_order::relaxed);
  work_state.notify_all();
  work_state.wait(WorkState::Running, std::memory_order::relaxed);
#if defined(MCTS_ENABLE_PROFILE)
  MCTSProfiler::ProfileAggregator::instance().print(
      static_cast<uint64_t>(simulations_completed.load(std::memory_order::acquire)));
#endif
}

int MCTSAgent::Impl::last_move_idx() const { return root_node().prior_action_idx; }

int MCTSAgent::Impl::next_move_idx() const {
  const auto &root = root_node();
  int max_visits = -1;
  int best_move_idx = -1;
  for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
    if (root.children[i] != nullptr) {
      int child_visits = root.children[i]->stats->metrics.load().visit_count;
      if (child_visits > max_visits) {
        max_visits = child_visits;
        best_move_idx = i;
      }
    }
  }
  return best_move_idx;
}

void MCTSAgent::Impl::apply_move(int move_idx) {
  assert(work_state.load() != WorkState::Running);
  auto &old_root = this->root_node();
  if (move_idx < 0 || move_idx >= Config::BOARD_SQUARES) {
    throw std::out_of_range("MCTS move index is outside the board");
  }
  if (!old_root.legal_moves[move_idx]) {
    throw std::invalid_argument("MCTS move is not legal in the current position");
  }

  auto [r, c] = Utils::index_to_coordinate(move_idx);
  root_board[r][c] = old_root.current_color;
  if (old_root.children.get(move_idx) == nullptr) {
    old_root.children.try_construct_at(move_idx, nullptr, 1.0f, old_root.opponent_color, move_idx, root_board);
  }
  root_ptr = old_root.children.take(move_idx, *root_stats);
  root_ptr->parent = nullptr; // reset parent to nullptr for the new root
  // Ensure new root is evaluated (no race condition for root)
  if (!root_ptr->is_end_node()) {
    root_ptr->stats->backup_factors.store({0, EXPANDING});
    root_ptr->evaluate_sync(root_board);
  }
}

// MCTSAgent forwarding implementations

MCTSAgent::MCTSAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color, int num_threads,
                     int target_simulations)
    : impl_(std::make_unique<Impl>(initial_board, player_color, num_threads, target_simulations)) {}

MCTSAgent::~MCTSAgent() = default;

const Utils::Board &MCTSAgent::last_move_board() const { return impl_->last_move_board(); }

void MCTSAgent::apply_move(int move_idx) { impl_->apply_move(move_idx); }

void MCTSAgent::generate_next_move() { impl_->generate_next_move(); }

int MCTSAgent::next_move_idx() const { return impl_->next_move_idx(); }

float MCTSAgent::get_win_rate() const { return impl_->get_win_rate(); }

Utils::STONE_COLOR MCTSAgent::get_current_player() const { return impl_->get_current_player(); }

} // namespace MCTS
