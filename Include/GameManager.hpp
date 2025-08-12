#pragma once

#include "ConsoleUI.hpp"
#include "GameRecord.hpp"
#include "GameSettings.hpp"
#include "ThinkingTimer.hpp"
#include "mcts.hpp"
#include "network.hpp"

class GameManager {
public:
  GameManager();
  void run();

private:
  using AgentType = MCTS::MCTSAgent;
  // using AgentType = NetworkAgent;

  enum class GameState { MAIN_MENU, SETTINGS, GAME_SETUP, GAME_PLAYING, EXIT };

  GameState current_state;
  GameSettings settings;
  ConsoleUI ui;
  ThinkingTimer thinking_timer;

  // Game-specific state
  struct PlayState {
    bool player_is_black;
    bool game_ended;
    GomokuRecord::GomokuGameRecord record;
    int consecutive_passes;
    std::unique_ptr<AgentType> agent;
  } game;

  void handle_main_menu();
  void handle_settings();
  void handle_game_setup();
  void handle_game_play();

  void initialize_game();
  void game_loop();
  void end_game(const std::string &reason);
  void save_game_record();

  void apply_fixed_opening(Utils::Board &board, ConsoleUI::OpeningChoice choice);
  bool check_win(const Utils::Board &board, Utils::STONE_COLOR player);

  // AI-specific logic
  bool ai_should_swap(const Utils::Board &board);
  std::vector<int> ai_get_n_moves(const Utils::Board &board, int n);
  int ai_choose_from_player_moves(const Utils::Board &board, const std::vector<int> &player_moves);

  void handle_player_turn(Utils::STONE_COLOR &current_player, int &move_count);
  void handle_ai_turn(Utils::STONE_COLOR &current_player, int &move_count);
  void handle_fifth_move_player(Utils::STONE_COLOR &current_player, int &move_count);
  void handle_fifth_move_ai(Utils::STONE_COLOR &current_player, int &move_count);
};
