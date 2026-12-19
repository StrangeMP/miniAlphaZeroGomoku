#pragma once

#include "ConsoleUI.hpp"
#include "GameSettings.hpp"
#include "agent.hpp"
#include <memory>
#include <optional>
#include <string>
#include <vector>

class GameManager {
public:
  GameManager();
  void run();

private:
  enum class AgentKind { MCTS = 1, NETWORK, HUMAN };

  struct Competitor {
    std::string name;
    Utils::STONE_COLOR color;
    AgentKind kind;
    std::unique_ptr<Agent> agent;
  };

  GameSettings settings;
  ConsoleUI ui;

  AgentKind select_agent(const std::string &competitor_name);
  std::string agent_kind_name(AgentKind kind) const;
  std::string competitor_label(const Competitor &competitor) const;
  Competitor create_competitor(const std::string &name, Utils::STONE_COLOR color, AgentKind kind,
                               const Utils::Board &initial_board);
  Competitor &competitor_for_color(Competitor &first, Competitor &second, Utils::STONE_COLOR color) const;
  int choose_opening_move(Competitor &opener, const Utils::Board &board, Utils::STONE_COLOR color, int radius);
  std::vector<int> get_fifth_move_candidates(Competitor &black, const Utils::Board &board);
  int choose_fifth_move(Competitor &white, const Utils::Board &board, const std::vector<int> &candidates);
  bool is_legal_move(const Utils::Board &board, int move_idx, Utils::STONE_COLOR color) const;
  void apply_move(Competitor &first, Competitor &second, int move_idx) const;
  void play_game();
  bool is_winning_move(const Utils::Board &board, int move_idx, Utils::STONE_COLOR color) const;
  void print_board(const Utils::Board &board, int last_move_idx) const;
  void print_win_rates(const Competitor &black, const Competitor &white,
                       std::optional<Utils::STONE_COLOR> winner, bool draw) const;
  std::string format_win_rate(const Competitor &competitor,
                              std::optional<Utils::STONE_COLOR> winner, bool draw) const;
};
