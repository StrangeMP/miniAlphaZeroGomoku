#include "mcts.hpp"
#include "config.hpp"
#include "forbid.hpp"
#include "mcts_profiler.hpp"
#include "network.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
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

  NodeStats() noexcept { backup_factors.store(BackupFactors{0U, EXPANSION::UNEXPANDED}, std::memory_order_relaxed); }
};

struct ChildSlots;

struct Node {
  using EXPANSION = NodeStats::EXPANSION;
  using BackupFactors = NodeStats::BackupFactors;
  using Metrics = NodeStats::Metrics;

  static constexpr float VIRTUAL_LOSS_VALUE = 1.0f;
  Node *parent;
  Utils::STONE_COLOR current_color;
  Utils::STONE_COLOR opponent_color;
  float prior_p;
  int prior_action_idx;
  float end_node_value = 0.0f; // Only used for terminal nodes (game ended)
  bool is_end_node_ = false;

  NodeStats stats;
  Network::ResultType network_result; // Contains both policy and value from network
  std::array<bool, Config::BOARD_SQUARES> legal_moves;
  std::atomic<ChildSlots *> children{nullptr}; // Lazily allocated on first child creation

public:
  Node(Node *parent_, float prior, Utils::STONE_COLOR turn, int action_idx);
  ~Node();

  Node(const Node &) = delete;
  Node &operator=(const Node &) = delete;
  Node(Node &&) = delete;
  Node &operator=(Node &&) = delete;

  void initialize(const Utils::Board &board);

  // Lazy child-array accessors
  ChildSlots *get_children() const noexcept { return children.load(std::memory_order::acquire); }
  ChildSlots *ensure_children();

  // Helper methods to access policy and value
  const Network::PolicyOut_T &policy() const;
  float value() const;

  // State checking methods
  bool is_end_node() const;

  // Node expansion and evaluation
  void submit_eval_request(const Utils::Board &board);
  void evaluate_sync(const Utils::Board &board);

  // MCTS operations
  float score(float c_sqrt_parent_visits) const;
  std::pair<int, Node *> select_child(float c_puct) const;

private:
  // Game state checking (checks 5-in-a-row win from prior_action_idx)
  bool check_win(const Utils::Board &board) const;
};

// Compact 225-pointer child table (1.8 KB, zero per-slot constructors), lazily allocated per internal node.
struct ChildSlots {
  static Node *constructing_sentinel() noexcept { return reinterpret_cast<Node *>(static_cast<uintptr_t>(1)); }

  std::array<std::atomic<Node *>, Config::BOARD_SQUARES> arr{};

  ~ChildSlots() {
    Node *sentinel = constructing_sentinel();
    for (auto &slot : arr) {
      Node *p = slot.load(std::memory_order::relaxed);
      if (p != nullptr && p != sentinel) {
        delete p;
      }
    }
  }

  Node *get(size_t idx) const noexcept {
    Node *p = arr[idx].load(std::memory_order::acquire);
    return (p != nullptr && p != constructing_sentinel()) ? p : nullptr;
  }

  Node *operator[](size_t idx) const noexcept { return get(idx); }

  std::unique_ptr<Node> take(size_t idx) {
    Node *p = arr[idx].exchange(nullptr, std::memory_order::relaxed);
    if (p == nullptr || p == constructing_sentinel()) [[unlikely]] {
      throw std::logic_error("Cannot take an unconstructed MCTS child");
    }
    return std::unique_ptr<Node>(p);
  }

  Node *get_or_construct(size_t idx, Node *parent_, float prior, Utils::STONE_COLOR turn, int action_idx,
                         const Utils::Board &current_board) {
    auto &slot = arr[idx];
    Node *sentinel = constructing_sentinel();
    Node *expected = nullptr;
    if (slot.compare_exchange_strong(expected, sentinel, std::memory_order::relaxed, std::memory_order::acquire)) {
      MCTS_PROFILE_SCOPE(child_construct_ns);
      MCTS_NVTX_SCOPE("MCTS child construction");
      std::unique_ptr<Node> child;
      try {
        child = std::make_unique<Node>(parent_, prior, turn, action_idx);
        MCTS_PROFILE_INCREMENT(nodes_allocated);
        child->initialize(current_board);
      } catch (...) {
        slot.store(nullptr, std::memory_order::release);
        slot.notify_all();
        throw;
      }
      Node *raw = child.release();
      slot.store(raw, std::memory_order::release);
      slot.notify_all();
      return raw;
    }

    if (expected == sentinel) {
      MCTS_PROFILE_INCREMENT(slot_wait_count);
      MCTS_PROFILE_SCOPE(slot_wait_ns);
      while (expected == sentinel) {
        slot.wait(sentinel, std::memory_order::relaxed);
        expected = slot.load(std::memory_order::acquire);
      }
    }
    return expected;
  }
};

struct MCTSAgent::Impl {
  std::unique_ptr<Node> root_ptr;
  Utils::Board root_board;
  int target_simulations;
  float c_puct;
  int max_consecutive_collisions;

  std::atomic<int> simulations_started{0};
  std::barrier<> start_barrier;
  std::barrier<> done_barrier;
  bool stop_workers = false;
  std::vector<std::jthread> worker_threads;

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
};

using enum Node::EXPANSION;

// Node implementations

Node::Node(Node *parent_, float prior, Utils::STONE_COLOR turn, int action_idx)
    : parent(parent_), current_color(turn), opponent_color(turn == Utils::BLACK ? Utils::WHITE : Utils::BLACK),
      prior_p(prior), prior_action_idx(action_idx) {}

Node::~Node() { delete children.load(std::memory_order::relaxed); }

ChildSlots *Node::ensure_children() {
  ChildSlots *c = children.load(std::memory_order::acquire);
  if (c != nullptr) {
    return c;
  }
  auto created = std::make_unique<ChildSlots>();
  ChildSlots *expected = nullptr;
  if (children.compare_exchange_strong(expected, created.get(), std::memory_order::release,
                                       std::memory_order::acquire)) {
    return created.release();
  }
  return expected;
}

void Node::initialize(const Utils::Board &board) {
  MCTS_PROFILE_SCOPE(node_init_ns);
  MCTS_NVTX_SCOPE("MCTS node initialization");
  if (prior_action_idx != -1 && check_win(board)) {
    is_end_node_ = true;
    end_node_value = -1.0f;
    stats.backup_factors.store(NodeStats::BackupFactors{0U, EXPANSION::END_NODE}, std::memory_order::relaxed);
    return;
  }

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

  if (legal_count == 0) {
    is_end_node_ = true;
    end_node_value = (empty_count == 0) ? 0.0f : -1.0f;
    stats.backup_factors.store(NodeStats::BackupFactors{0U, EXPANSION::END_NODE}, std::memory_order::relaxed);
  } else {
    // CRITICAL: Don't evaluate immediately to fix virtual loss timing.
    // Network evaluation happens AFTER virtual loss is applied.
    is_end_node_ = false;
    end_node_value = 0.0f;
    stats.backup_factors.store(NodeStats::BackupFactors{0U, EXPANSION::UNEXPANDED}, std::memory_order::relaxed);
  }
}

bool Node::is_end_node() const { return is_end_node_; }

const Network::PolicyOut_T &Node::policy() const { return network_result.first; }

float Node::value() const { return is_end_node() ? end_node_value : network_result.second; }

void Node::submit_eval_request(const Utils::Board &board) {
  Network::InferEngine::getInstance().submitAsync(this, board, this->current_color);
}

void Node::evaluate_sync(const Utils::Board &board) {
  Network::InferEngine::getInstance().evalSync(board, this->current_color, network_result.first, network_result.second);
  stats.backup_factors.store(NodeStats::BackupFactors{0U, EXPANSION::EXPANDED}, std::memory_order::release);
}

float Node::score(float c_sqrt_parent_visits) const {
  auto [visit_count, value_sum] = stats.metrics.load(std::memory_order_relaxed);
  // Values are stored from this node's perspective; selection uses the parent's perspective.
  float q = (visit_count == 0) ? 0.0f : -value_sum / static_cast<float>(visit_count);
  float u = prior_p * c_sqrt_parent_visits / (1.0f + visit_count);
  return q + u;
}

std::pair<int, Node *> Node::select_child(float c_puct) const {
  MCTS_PROFILE_SCOPE(select_ns);
  MCTS_NVTX_SCOPE("MCTS select_child");
  Node *best_child = nullptr;
  int best_action_idx = -1;
  float max_score = -std::numeric_limits<float>::infinity();
  const int current_node_total_visits = stats.metrics.load(std::memory_order_relaxed).visit_count;
  const float c_sqrt_n = c_puct * std::sqrt(static_cast<float>(current_node_total_visits));
  const ChildSlots *child_slots = get_children();

  if (child_slots == nullptr) {
    // No children constructed yet: pure policy argmax (zero atomic loads).
    const auto &pol = policy();
    for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
      if (!legal_moves[i]) {
        continue;
      }
      const float s = pol[i] * c_sqrt_n;
      if (s > max_score) {
        max_score = s;
        best_action_idx = i;
      }
    }
    return {best_action_idx, nullptr};
  }

  const auto &pol = policy();
  for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
    if (!legal_moves[i]) {
      continue;
    }

    Node *child_ptr = child_slots->get(i);
    const float s = (child_ptr != nullptr) ? child_ptr->score(c_sqrt_n) : pol[i] * c_sqrt_n;

    if (s > max_score) {
      max_score = s;
      best_child = child_ptr;
      best_action_idx = i;
    }
  }

  return {best_action_idx, best_child};
}

bool Node::check_win(const Utils::Board &board) const {
  const int B_SIZE = Config::BOARD_SIZE;
  const auto [R, C] = Utils::index_to_coordinate(prior_action_idx);
  static constexpr int STONES_TO_WIN = 5;
  static constexpr int dr[] = {0, 1, 1, 1};
  static constexpr int dc[] = {1, 0, 1, -1};

  for (int i = 0; i < 4; ++i) {
    int count = 1;
    for (int k = 1; k < STONES_TO_WIN; ++k) {
      const int nr = R + k * dr[i];
      const int nc = C + k * dc[i];
      if (nr >= 0 && nr < B_SIZE && nc >= 0 && nc < B_SIZE && board[nr][nc] == opponent_color) {
        count++;
      } else {
        break;
      }
    }
    for (int k = 1; k < STONES_TO_WIN; ++k) {
      const int nr = R - k * dr[i];
      const int nc = C - k * dc[i];
      if (nr >= 0 && nr < B_SIZE && nc >= 0 && nc < B_SIZE && board[nr][nc] == opponent_color) {
        count++;
      } else {
        break;
      }
    }
    if (count >= STONES_TO_WIN) {
      return true;
    }
  }
  return false;
}

namespace {

enum class SimResult : uint8_t { Collision, SubmittedLeaf, HitEndNode };

struct PermitGuard {
  bool active = false;
  PermitGuard() {
    Network::InferEngine::getInstance().acquirePermit();
    active = true;
  }
  ~PermitGuard() {
    if (active) {
      Network::InferEngine::getInstance().releasePermit();
    }
  }
  void consume() noexcept { active = false; }
};

void apply_virtual_loss(Node *node) {
  using Metrics = Node::Metrics;
  Metrics old_metrics = node->stats.metrics.load(std::memory_order::relaxed);
  Metrics new_metrics;
  do {
    new_metrics = {old_metrics.visit_count + 1U, old_metrics.value_sum + Node::VIRTUAL_LOSS_VALUE};
  } while (!node->stats.metrics.compare_exchange_weak(old_metrics, new_metrics, std::memory_order::relaxed,
                                                      std::memory_order::relaxed) &&
           MCTS_PROFILE_CAS_RETRY(metrics_cas_retries));
  MCTS_PROFILE_INCREMENT(metrics_cas_updates);
}

template <bool from_end_node> void backup_from(Node *node) {
  MCTS_NVTX_SCOPE("MCTS backup");
  Node *current = node;
  const float backup_value = node->value();
  const uint32_t collisions =
      from_end_node ? 0U : node->stats.backup_factors.load(std::memory_order::relaxed).collisions;
  // Replace this evaluation's virtual loss and remove losses from colliding paths.
  const float virtual_loss_count = static_cast<float>(collisions) + 1.0f;
  const float delta_value[2] = {
      backup_value - Node::VIRTUAL_LOSS_VALUE * virtual_loss_count, // perspective of this node
      -backup_value - Node::VIRTUAL_LOSS_VALUE * virtual_loss_count // perspective of parent node
  };

  for (int i = 0; current != nullptr; i ^= 1, current = current->parent) {
    auto old_metrics = current->stats.metrics.load(std::memory_order::relaxed);
    Node::Metrics new_metrics;
    do {
      new_metrics = {old_metrics.visit_count - collisions, old_metrics.value_sum + delta_value[i]};
    } while (!current->stats.metrics.compare_exchange_weak(old_metrics, new_metrics, std::memory_order::relaxed,
                                                           std::memory_order::relaxed) &&
             MCTS_PROFILE_CAS_RETRY(metrics_cas_retries));
    MCTS_PROFILE_INCREMENT(metrics_cas_updates);
  }
}

void backup_from_end_node(Node *node) {
  MCTS_PROFILE_SCOPE(backup_ns);
  backup_from<true>(node);
}

Node::EXPANSION acquire_for_expansion(Node *node) {
  if (node->is_end_node()) {
    return END_NODE;
  }
  using BF = Node::BackupFactors;
  BF old_bfs = node->stats.backup_factors.load(std::memory_order::acquire);
  while (true) {
    switch (old_bfs.expansion) {
      case UNEXPANDED: {
        BF new_bfs{old_bfs.collisions, EXPANDING};
        if (node->stats.backup_factors.compare_exchange_strong(old_bfs, new_bfs, std::memory_order::relaxed,
                                                               std::memory_order::acquire)) {
          MCTS_PROFILE_INCREMENT(backup_factors_cas_updates);
          return UNEXPANDED;
        }
        MCTS_PROFILE_INCREMENT(backup_factors_cas_retries);
        break;
      }
      case EXPANDING: {
        BF new_bfs{old_bfs.collisions + 1U, EXPANDING};
        if (node->stats.backup_factors.compare_exchange_strong(old_bfs, new_bfs, std::memory_order::release,
                                                               std::memory_order::acquire)) {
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

SimResult try_simulate(Node *node, Utils::Board &thread_board, float c_puct) {
  MCTS_PROFILE_SCOPE(try_simulate_total_ns);
  MCTS_NVTX_SCOPE("MCTS try_simulate");
  while (true) {
    apply_virtual_loss(node);
    switch (acquire_for_expansion(node)) {
      case UNEXPANDED:
        node->submit_eval_request(thread_board);
        return SimResult::SubmittedLeaf;
      case EXPANDING:
        MCTS_PROFILE_INCREMENT(collisions);
        return SimResult::Collision;
      case EXPANDED: {
        MCTS_PROFILE_INCREMENT(total_descents);
        auto [best_action_idx, next_node] = node->select_child(c_puct);
        if (best_action_idx < 0) [[unlikely]] {
          throw std::logic_error("Expanded MCTS node has no legal moves");
        }
        auto [r, c] = Utils::index_to_coordinate(best_action_idx);
        thread_board[r][c] = node->current_color;
        if (next_node == nullptr) {
          next_node = node->ensure_children()->get_or_construct(
              best_action_idx, node, node->policy()[best_action_idx], node->opponent_color, best_action_idx,
              thread_board);
          if (next_node == nullptr) {
            return SimResult::Collision;
          }
        }
        node = next_node;
        break;
      }
      case END_NODE:
        MCTS_PROFILE_INCREMENT(end_node_hits);
        backup_from_end_node(node);
        return SimResult::HitEndNode;
    }
  }
}

} // namespace

void NodePostEvalCallback(Node *node, const Network::PolicyOut_T &policy, const Network::ValueOut_T value) {
  using EXPANSION = Node::EXPANSION;
  using BF = Node::BackupFactors;
  node->network_result = {policy, value};
  auto bfs = node->stats.backup_factors.load(std::memory_order::relaxed);
  while (true) {
    assert(bfs.expansion == EXPANSION::EXPANDING);
    BF expanded{bfs.collisions, EXPANSION::EXPANDED};
    if (node->stats.backup_factors.compare_exchange_weak(bfs, expanded, std::memory_order::acq_rel,
                                                         std::memory_order::relaxed)) {
      MCTS_PROFILE_INCREMENT(backup_factors_cas_updates);
      break;
    }
    MCTS_PROFILE_INCREMENT(backup_factors_cas_retries);
  }

  backup_from<false>(node);
}

// MCTSAgent::Impl implementations

MCTSAgent::Impl::Impl(const Utils::Board &initial_board, Utils::STONE_COLOR player_color, int num_threads,
                      int target_simulations)
    : root_ptr(std::make_unique<Node>(nullptr, 1.0f, player_color, -1)), root_board(initial_board),
      target_simulations(target_simulations), c_puct(Config::get().c_puct),
      max_consecutive_collisions(Config::get().max_consecutive_collisions),
      start_barrier(std::max(1, num_threads) + 1), done_barrier(std::max(1, num_threads) + 1) {
  auto &root = root_node();
  root.initialize(root_board);
  if (!root.is_end_node()) {
    root.evaluate_sync(root_board);
  }
  const int worker_count = std::max(1, num_threads);
  worker_threads.reserve(static_cast<size_t>(worker_count));
  for (int i = 0; i < worker_count; ++i) {
    worker_threads.emplace_back(&MCTSAgent::Impl::worker_loop, this);
  }
}

MCTSAgent::Impl::~Impl() {
  stop_workers = true;
  start_barrier.arrive_and_wait();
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
  auto [visit_count, value_sum] = root.stats.metrics.load(std::memory_order::relaxed);
  if (visit_count == 0) {
    return std::clamp((root.value() + 1.0f) / 2.0f, 0.0f, 1.0f);
  }
  return std::clamp((value_sum / visit_count + 1.0f) / 2.0f, 0.0f, 1.0f);
}

void MCTSAgent::Impl::generate_next_move() { run_mcts(); }

void MCTSAgent::Impl::run_single_simulation(Utils::Board &thread_board) {
  // Acquire backpressure permit BEFORE tree descent so sleeping threads never hold EXPANDING leaves / virtual loss.
  PermitGuard permit;
  Node *node = &root_node();
  int consecutive_collisions = 0;
  while (true) {
    thread_board = root_board;
    const SimResult res = try_simulate(node, thread_board, c_puct);
    if (res == SimResult::SubmittedLeaf) {
      permit.consume();
      return;
    }
    if (res == SimResult::HitEndNode) {
      return; // PermitGuard releases permit on return.
    }
    if (++consecutive_collisions >= max_consecutive_collisions) {
      Network::InferEngine::getInstance().requestFlush();
      std::this_thread::yield();
      consecutive_collisions = 0;
    }
  }
}

void MCTSAgent::Impl::worker_loop() {
  Utils::Board thread_board{};
  while (true) {
    start_barrier.arrive_and_wait();
    if (stop_workers) {
      return;
    }
    MCTS_PROFILE_RESET_THREAD();
    while (simulations_started.fetch_add(1, std::memory_order::relaxed) < target_simulations) {
      run_single_simulation(thread_board);
      MCTS_PROFILE_INCREMENT(simulations);
    }
    MCTS_PROFILE_MERGE_THREAD();
    done_barrier.arrive_and_wait();
  }
}

void MCTSAgent::Impl::run_mcts() {
#if defined(MCTS_ENABLE_PROFILE)
  MCTSProfiler::ProfileAggregator::instance().reset();
#endif
  if (target_simulations <= 0) {
    return;
  }
  simulations_started.store(0, std::memory_order::relaxed);
  start_barrier.arrive_and_wait();
  done_barrier.arrive_and_wait();
  Network::InferEngine::getInstance().drain();
#if defined(MCTS_ENABLE_PROFILE)
  MCTSProfiler::ProfileAggregator::instance().print(static_cast<uint64_t>(target_simulations));
#endif
}

int MCTSAgent::Impl::next_move_idx() const {
  const auto &root = root_node();
  const ChildSlots *child_slots = root.get_children();
  if (child_slots == nullptr) {
    return -1;
  }
  int max_visits = -1;
  int best_move_idx = -1;
  for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
    if (const Node *child = child_slots->get(i); child != nullptr) {
      const int child_visits = child->stats.metrics.load(std::memory_order::relaxed).visit_count;
      if (child_visits > max_visits) {
        max_visits = child_visits;
        best_move_idx = i;
      }
    }
  }
  return best_move_idx;
}

void MCTSAgent::Impl::apply_move(int move_idx) {
  auto &old_root = this->root_node();
  if (move_idx < 0 || move_idx >= Config::BOARD_SQUARES) {
    throw std::out_of_range("MCTS move index is outside the board");
  }
  if (!old_root.legal_moves[move_idx]) {
    throw std::invalid_argument("MCTS move is not legal in the current position");
  }

  auto [r, c] = Utils::index_to_coordinate(move_idx);
  root_board[r][c] = old_root.current_color;
  ChildSlots *child_slots = old_root.ensure_children();
  if (child_slots->get(move_idx) == nullptr) {
    child_slots->get_or_construct(move_idx, nullptr, 1.0f, old_root.opponent_color, move_idx, root_board);
  }
  root_ptr = child_slots->take(move_idx);
  root_ptr->parent = nullptr; // reset parent to nullptr for the new root
  // Ensure new root is evaluated if it was not already expanded during search.
  if (!root_ptr->is_end_node() &&
      root_ptr->stats.backup_factors.load(std::memory_order::acquire).expansion != EXPANDED) {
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
