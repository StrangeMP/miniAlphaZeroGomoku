#include "GameManager.hpp"
#include "config.hpp"
#include "forbid.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <thread>

GameManager::GameManager() : current_state(GameState::MAIN_MENU) { settings.loadFromFile(); }

void GameManager::run() {
  while (current_state != GameState::EXIT) {
    switch (current_state) {
      case GameState::MAIN_MENU:
        handle_main_menu();
        break;
      case GameState::SETTINGS:
        handle_settings();
        break;
      case GameState::GAME_SETUP:
        handle_game_setup();
        break;
      case GameState::GAME_PLAYING:
        handle_game_play();
        break;
      case GameState::EXIT:
        break;
    }
  }
}

void GameManager::handle_main_menu() {
  ui.clear_screen();
  auto choice = ui.show_main_menu();
  switch (choice) {
    case ConsoleUI::MainMenuChoice::START_GAME:
      current_state = GameState::GAME_SETUP;
      break;
    case ConsoleUI::MainMenuChoice::SETTINGS:
      current_state = GameState::SETTINGS;
      break;
    case ConsoleUI::MainMenuChoice::EXIT:
      current_state = GameState::EXIT;
      break;
  }
}

void GameManager::handle_settings() {
  ui.show_settings_menu(settings);
  current_state = GameState::MAIN_MENU;
}

void GameManager::handle_game_setup() {
  ui.clear_screen();
  auto turn_choice = ui.show_game_setup_menu();
  bool player_goes_first = (turn_choice == ConsoleUI::GameSetupChoice::PLAYER_FIRST);

  Utils::Board board{}; // Zero-initialized

  if (!player_goes_first) { // AI is Black
    auto opening_choice = ui.show_fixed_opening_menu();
    apply_fixed_opening(board, opening_choice);
    ui.print_message("Fixed opening applied!");
  } else { // Player is Black
    ui.print_message("You go first, please input 2 coordinates for the opening.");
    apply_fixed_opening(board, ConsoleUI::OpeningChoice::CUSTOM);
  }

  ui.print_message("\n=== Current Opening Board ===");
  ui.print_board_with_messages(board);

  bool should_swap = false;
  if (player_goes_first) { // AI is White, decides to swap
    should_swap = ai_should_swap(board);
    ui.print_message("AI decides to " + std::string(should_swap ? "swap" : "not swap") + " colors.");
    std::this_thread::sleep_for(std::chrono::seconds(2));
  } else { // Player is White, decides to swap
    should_swap = ui.ask_for_swap();
    ui.print_message("You decided to " + std::string(should_swap ? "swap" : "not swap") + " colors.");
  }

  game.player_is_black = player_goes_first;
  if (should_swap) {
    game.player_is_black = !game.player_is_black;
    ui.print_message("Colors swapped! You will play as " + std::string(game.player_is_black ? "Black." : "White."));
  }

  game.agent = std::make_unique<AgentType>(board, Utils::WHITE, settings);
  game.record = GomokuRecord::GomokuGameRecord(settings.getString("Player name"), settings.getString("AI name"));
  thinking_timer.startGame();
  current_state = GameState::GAME_PLAYING;
}

void GameManager::handle_game_play() {
  initialize_game();
  game_loop();
  end_game("");
}

void GameManager::initialize_game() {
  game.game_ended = false;
  game.consecutive_passes = 0;
}

void GameManager::game_loop() {
  Utils::STONE_COLOR current_player = Utils::WHITE;
  int move_count = 4;

  ui.show_game_start_instructions();
  ui.print_board_with_messages(game.agent->last_move_board());

  while (!game.game_ended && move_count < Config::BOARD_SQUARES) {
    bool is_player_turn = (current_player == Utils::BLACK && game.player_is_black) ||
                          (current_player == Utils::WHITE && !game.player_is_black);

    if (is_player_turn) {
      handle_player_turn(current_player, move_count);
    } else {
      handle_ai_turn(current_player, move_count);
    }

    if (game.game_ended)
      break;

    ui.add_message("AI Win Rate: " + std::to_string(game.agent->get_win_rate()));
    ui.print_board_with_messages(game.agent->last_move_board());

    if (check_win(game.agent->last_move_board(), current_player)) {
      ui.show_winner(current_player);
      game.record.setResult(game.player_is_black == (current_player == Utils::BLACK) ? 1 : 2);
      game.game_ended = true;
      break;
    }

    current_player = (current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK);
    move_count++;
  }

  if (!game.game_ended) {
    ui.show_draw();
    game.record.setResult(0);
  }
}

void GameManager::handle_player_turn(Utils::STONE_COLOR &current_player, int &move_count) {
  if (move_count == 5) {
    handle_fifth_move_player(current_player, move_count);
    return;
  }

  std::string input = ui.get_user_command(current_player);

  if (input == "quit") {
    game.game_ended = true;
    return;
  }

  if (input == "undo") {
    game.agent->undo_last_move();
    game.agent->undo_last_move();
    if (game.record.getCurrentStep() > 0)
      game.record.undoLastMove();
    if (game.record.getCurrentStep() > 0)
      game.record.undoLastMove();
    move_count = (std::max)(4, move_count - 2);
    game.consecutive_passes = 0;
    return;
  }

  if (input == "pass") {
    game.agent->apply_move(Network::PASS_IDX);
    game.record.addMove(current_player, -1);
    game.consecutive_passes++;
  } else {
    auto coord_result = ui.parse_coordinate(input);
    if (!coord_result.valid) {
      ui.add_message(coord_result.error_message);
      return; // Let player try again
    }

    if (game.agent->last_move_board()[coord_result.y][coord_result.x] != Utils::EMPTY) {
      ui.add_message("Position already occupied!");
      return;
    }

    if (current_player == Utils::BLACK) {
      ForbidChecker f(game.agent->last_move_board());
      if (f.isForbidden(coord_result.index)) {
        ui.add_message("Illegal move! This position is forbidden for Black.");
        return;
      }
    }

    game.agent->apply_move(coord_result.index);
    game.record.addMove(current_player, coord_result.index);
    game.consecutive_passes = 0;
  }
  ui.show_player_move(input);
}

void GameManager::handle_ai_turn(Utils::STONE_COLOR &current_player, int &move_count) {
  if (move_count == 5) {
    handle_fifth_move_ai(current_player, move_count);
    return;
  }

  ui.show_ai_thinking();
  thinking_timer.startThinking();
  auto start = std::chrono::high_resolution_clock::now();

  game.agent->generate_next_move();
  int move_idx = game.agent->next_move_idx();

  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
  thinking_timer.stopThinking();

  ui.show_ai_move(move_idx, duration.count());
  game.agent->apply_move(move_idx);
  game.record.addMove(current_player, move_idx);

  if (move_idx == Network::PASS_IDX) {
    game.consecutive_passes++;
  } else {
    game.consecutive_passes = 0;
  }
}

void GameManager::handle_fifth_move_player(Utils::STONE_COLOR &current_player, int &move_count) {
  ui.print_message("\n=== Fifth Move Selection (Player's Turn) ===");
  int num_positions = ui.get_player_choice(2, 5, "How many positions do you want to offer? (2-5)");

  std::vector<int> player_moves;
  ui.print_message("Please enter " + std::to_string(num_positions) + " coordinates:");
  for (int i = 0; i < num_positions; i++) {
    auto coord_result =
        ui.get_user_coordinate(game.agent->last_move_board(), "Enter coordinate " + std::to_string(i + 1));
    player_moves.push_back(coord_result.index);
  }

  ui.display_coordinate_list(player_moves, "You offered " + std::to_string(num_positions) + " positions:");
  int ai_choice = ai_choose_from_player_moves(game.agent->last_move_board(), player_moves);

  ui.print_message("AI chose position: " + ui.index_to_coordinate(ai_choice));
  game.agent->apply_move(ai_choice);
  game.record.addMove(current_player, ai_choice);
  game.consecutive_passes = 0;
}

void GameManager::handle_fifth_move_ai(Utils::STONE_COLOR &current_player, int &move_count) {
  ui.print_message("\n=== Fifth Move Selection (AI's Turn) ===");
  int num_positions = ui.get_player_choice(2, 5, "How many positions do you want AI to offer? (2-5)");

  std::vector<int> n_moves = ai_get_n_moves(game.agent->last_move_board(), num_positions);
  ui.display_coordinate_list(n_moves, "AI suggests " + std::to_string(num_positions) + " possible moves:");

  int choice_idx =
      ui.get_player_choice(1, num_positions, "Please choose a move (1-" + std::to_string(num_positions) + ")");
  int move_idx = n_moves[choice_idx - 1];

  ui.print_message("You chose move " + std::to_string(choice_idx) + ".");
  game.agent->apply_move(move_idx);
  game.record.addMove(current_player, move_idx);
  game.consecutive_passes = 0;
}

void GameManager::end_game(const std::string &reason) {
  thinking_timer.stopGame();
  ui.clear_screen();
  ui.show_final_board(game.agent->last_move_board());

  if (!reason.empty()) {
    ui.print_message(reason);
  }

  ui.show_game_summary(thinking_timer.getTotalThinkingTime());
  save_game_record();

  ui.wait_for_key();
  current_state = GameState::MAIN_MENU;
}

void GameManager::save_game_record() {
  std::string result_str(game.record.getResult());

  std::string filename =
      "C5-" + settings.getString("Player name") + " vs " + settings.getString("AI name") + "-" + result_str + ".txt";
  game.record.saveToFile(filename);
  ui.show_game_record(game.record.toString(), filename);
}

void GameManager::apply_fixed_opening(Utils::Board &board, ConsoleUI::OpeningChoice choice) {
  for (auto &row : board)
    std::fill(row.begin(), row.end(), Utils::EMPTY);

  switch (choice) {
    case ConsoleUI::OpeningChoice::SUSEI:
      board[7][7] = Utils::BLACK;
      board[8][7] = Utils::WHITE;
      board[9][9] = Utils::BLACK;
      break;
    case ConsoleUI::OpeningChoice::CHOSEI:
      board[7][7] = Utils::BLACK;
      board[8][8] = Utils::WHITE;
      board[9][9] = Utils::BLACK;
      break;
    case ConsoleUI::OpeningChoice::RYUSEI:
      board[7][7] = Utils::BLACK;
      board[8][8] = Utils::WHITE;
      board[5][9] = Utils::BLACK;
      break;
    case ConsoleUI::OpeningChoice::CUSTOM:
      ui.print_message("\n=== Custom Opening Setup ===");
      ui.print_message("First move is fixed at H8 (Black)");
      board[7][7] = Utils::BLACK;
      auto coord1 = ui.get_user_coordinate(board, "Enter White's move");
      board[coord1.y][coord1.x] = Utils::WHITE;
      auto coord2 = ui.get_user_coordinate(board, "Enter Black's second move");
      board[coord2.y][coord2.x] = Utils::BLACK;
      break;
  }
}

bool GameManager::check_win(const Utils::Board &board, Utils::STONE_COLOR player) {
  int dr[] = {0, 1, 1, 1};
  int dc[] = {1, 0, 1, -1};

  for (int r = 0; r < Config::BOARD_SIZE; ++r) {
    for (int c = 0; c < Config::BOARD_SIZE; ++c) {
      if (board[r][c] != player)
        continue;
      for (int d = 0; d < 4; ++d) {
        int cnt = 0;
        for (int k = -4; k <= 4; ++k) {
          int nr = r + dr[d] * k, nc = c + dc[d] * k;
          if (nr >= 0 && nr < Config::BOARD_SIZE && nc >= 0 && nc < Config::BOARD_SIZE && board[nr][nc] == player) {
            cnt++;
            if (cnt >= 5)
              return true;
          } else {
            cnt = 0;
          }
        }
      }
    }
  }
  return false;
}

bool GameManager::ai_should_swap(const Utils::Board &board) {
  auto result = Network::evaluate(board, Utils::WHITE);
  return result->second < 0.0f;
}

std::vector<int> GameManager::ai_get_n_moves(const Utils::Board &board, int n) {
  auto policy_result = Network::evaluate(board, Utils::BLACK);
  std::vector<std::pair<int, float>> indexed_policy;
  indexed_policy.reserve(Config::BOARD_SQUARES);
  for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
    indexed_policy.emplace_back(i, policy_result->first[i]);
  }

  ForbidChecker f(board);
  for (int i = 0; i < Config::BOARD_SQUARES; ++i) {
    if (f.isForbidden(Utils::index_to_coordinate(i))) {
      indexed_policy[i].second = -std::numeric_limits<float>::infinity();
    }
  }

  std::partial_sort(indexed_policy.begin(), indexed_policy.begin() + n, indexed_policy.end(),
                    [](const auto &a, const auto &b) { return a.second > b.second; });

  std::vector<int> result;
  result.reserve(n);
  for (int i = 0; i < n; ++i) {
    result.push_back(indexed_policy[i].first);
  }
  return result;
}

int GameManager::ai_choose_from_player_moves(const Utils::Board &board, const std::vector<int> &player_moves) {
  auto result = Network::evaluate(board, Utils::BLACK);
  auto &[pi, _] = *result;
  int best_move = player_moves[0];
  float best_value = -std::numeric_limits<float>::infinity();
  for (int move : player_moves) {
    if (pi[move] > best_value) {
      best_value = pi[move];
      best_move = move;
    }
  }
  return best_move;
}
