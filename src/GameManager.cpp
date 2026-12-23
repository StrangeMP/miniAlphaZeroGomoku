#include "GameManager.hpp"
#include "config.hpp"
#include "forbid.hpp"
#include "mcts.hpp"
#include "network.hpp"
#include <algorithm>
#include <cstdlib>
#include <format>
#include <iostream>
#include <limits>
#include <print>
#include <stdexcept>

void ConsoleUI::clear_screen() {
#if defined(_WIN32) || defined(_WIN64)
  std::system("cls");
#else
  std::system("clear");
#endif
}

void ConsoleUI::print_board(const Utils::Board &board) {
  clear_screen();
  std::print("\n");
  std::print("   ");
  for (int i = 0; i < Config::BOARD_SIZE; i++) {
    std::print("{:2} ", i + 1);
  }
  std::print("\n");

  for (int i = 0; i < Config::BOARD_SIZE; i++) {
    std::print("{:2} ", i + 1);
    for (int j = 0; j < Config::BOARD_SIZE; j++) {
      char cell = '.';
      if (board[i][j] == Utils::BLACK)
        cell = 'X';
      else if (board[i][j] == Utils::WHITE)
        cell = 'O';
      std::print(" {} ", cell);
    }
    std::print("{:2}\n", i + 1);
  }

  std::print("     ");
  for (int i = 0; i < Config::BOARD_SIZE; i++) {
    std::print("{:2} ", static_cast<char>('A' + i));
  }
  std::print("\n\n");
}

void ConsoleUI::add_message(const std::string &message) {
  if (!message_buffer.empty()) {
    message_buffer += "\n";
  }
  message_buffer += message;
}

void ConsoleUI::print_buffered_messages() {
  if (!message_buffer.empty()) {
    std::println("{}", message_buffer);
  }
}

void ConsoleUI::clear_message_buffer() { message_buffer.clear(); }

void ConsoleUI::print_board_with_messages(const Utils::Board &board) {
  print_board(board);
  print_buffered_messages();
  clear_message_buffer();
}

ConsoleUI::MainMenuChoice ConsoleUI::show_main_menu() {
  std::println("\n=== Gomoku Game ===");
  std::println("1. Start Game");
  std::println("2. Settings");
  std::println("3. Exit");
  int choice = get_player_choice(1, 3, "Choose");
  return static_cast<MainMenuChoice>(choice);
}

ConsoleUI::GameSetupChoice ConsoleUI::show_game_setup_menu() {
  std::println("\n=== Game Setup ===");
  std::println("Choose first turn:");
  std::println("1. Player first");
  std::println("2. AI first");
  int choice = get_player_choice(1, 2, "Choose");
  return static_cast<GameSetupChoice>(choice);
}

ConsoleUI::OpeningChoice ConsoleUI::show_fixed_opening_menu() {
  std::println("\n=== Fixed Opening Selection ===");
  std::println("Choose a fixed opening:");
  std::println("1. 疏星局 (best opening) (B:H8,W:H9;B:J10)");
  std::println("2. 长星局 (B:H8;W:I9;B:J10)");
  std::println("3. 流星局 (B:H8;W:I9;B:J6)");
  std::println("4. 自定义开局(input 2 coordinates)");
  int choice = get_player_choice(1, 4, "Choose");
  return static_cast<OpeningChoice>(choice);
}

bool ConsoleUI::ask_for_swap() {
  std::print("Do you want to swap colors? (y/n): ");
  std::string swap_input;
  std::cin >> swap_input;
  return (swap_input == "y" || swap_input == "Y");
}

CoordinateResult ConsoleUI::get_user_coordinate(const Utils::Board &board, const std::string &prompt) {
  CoordinateResult result;
  bool valid_coordinate = false;

  while (!valid_coordinate) {
    std::string coord_input;
    std::print("{}: ", prompt);
    std::cin >> coord_input;

    result = parse_coordinate(coord_input);
    if (!result.valid) {
      std::println("{}", result.error_message);
      continue;
    }

    if (board[result.y][result.x] == Utils::EMPTY) {
      valid_coordinate = true;
    } else {
      std::println("Position already occupied! Please choose another position.");
    }
  }
  return result;
}

std::string ConsoleUI::get_user_command(Utils::STONE_COLOR player_color) {
  std::print("Your turn ({}): ", (player_color == Utils::BLACK ? "Black" : "White"));
  std::string input;
  std::cin >> input;
  return input;
}

void ConsoleUI::display_coordinate_list(const std::vector<int> &moves, const std::string &title) {
  std::println("{}", title);
  for (size_t i = 0; i < moves.size(); i++) {
    std::print("{}. {}\t", i + 1, index_to_coordinate(moves[i]));
  }
  std::print("\n");
}

int ConsoleUI::get_player_choice(int min_val, int max_val, const std::string &prompt) {
  int value;
  while (true) {
    std::print("{}: ", prompt);
    std::cin >> value;
    if (std::cin.good() && value >= min_val && value <= max_val) {
      return value;
    }
    std::cin.clear();
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::println("Invalid input! Please enter a number between {} and {}.", min_val, max_val);
  }
}

void ConsoleUI::show_game_start_instructions() {
  std::println("\n=== Game Start ===");
  std::println("Instructions:");
  std::println("- Place stone: Enter coordinates (e.g., H8)");
  std::println("- Undo: Enter 'undo'");
  std::println("- Quit: Enter 'quit'\n");
}

void ConsoleUI::show_ai_thinking() { add_message("AI is thinking..."); }

void ConsoleUI::show_ai_move(int move_idx, long long time_ms) {
  int r = move_idx / Config::BOARD_SIZE;
  int c = move_idx % Config::BOARD_SIZE;
  char col = 'A' + c;
  add_message(std::format("AI placed stone: {}{} | Time: {}ms", col, r + 1, time_ms));
}

void ConsoleUI::show_player_move(const std::string &input) { add_message(std::format("You placed stone: {}", input)); }

void ConsoleUI::show_winner(Utils::STONE_COLOR winner) {
  clear_screen();
  std::string winner_str = (winner == Utils::BLACK ? "Black" : "White");
  std::println("{} wins!", winner_str);
}

void ConsoleUI::show_draw() { std::println("Game is a draw!"); }

void ConsoleUI::show_final_board(const Utils::Board &board) {
  std::println("\n=== Final Board ===");
  print_board(board);
}

void ConsoleUI::show_game_summary(double total_thinking_time) {
  int total_seconds = static_cast<int>(total_thinking_time);
  int minutes = total_seconds / 60;
  int seconds = total_seconds % 60;
  std::println("\n=== Game Summary ===");
  std::println("Total AI thinking time: {:02}:{:02} (MM:SS)", minutes, seconds);
}

void ConsoleUI::show_game_record(const std::string &record, const std::string &filename) {
  std::println("\n=== Game Record ===");
  std::println("{}", record);
  std::println("\nGame record saved to: {}", filename);
}

void ConsoleUI::wait_for_key() {
  std::println("\nPress any key to return to main menu...");
  std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  std::cin.get();
}

void ConsoleUI::print_message(const std::string &message) { std::println("{}", message); }

CoordinateResult ConsoleUI::parse_coordinate(const std::string &input) {
  CoordinateResult result = {false, -1, -1, -1, ""};

  if (input.length() < 2) {
    result.error_message = "Invalid input format! Please use format: Letter + Number (e.g., H8).";
    return result;
  }

  char col = input[0];
  int row;
  try {
    row = std::stoi(input.substr(1));
  } catch (const std::exception &) {
    result.error_message = "Invalid row number! Please enter a valid number.";
    return result;
  }

  int x = col - 'A';
  int y = row - 1;

  if (x < 0 || x >= Config::BOARD_SIZE || y < 0 || y >= Config::BOARD_SIZE) {
    result.error_message = "Invalid coordinates! Please enter valid coordinates (e.g., A1-O15).";
    return result;
  }

  result.valid = true;
  result.x = x;
  result.y = y;
  result.index = y * Config::BOARD_SIZE + x;
  return result;
}

std::string ConsoleUI::index_to_coordinate(int index) {
  if (index < 0 || index >= Config::BOARD_SQUARES) {
    return "INVALID";
  }
  int r = index / Config::BOARD_SIZE;
  int c = index % Config::BOARD_SIZE;
  char col = 'A' + c;
  return std::string(1, col) + std::to_string(r + 1);
}

void GameManager::run() {
  while (true) {
    std::println("\n=== Gomoku Agent Arena ===");
    std::println("1. Start a game");
    std::println("2. Exit");
    switch (ui.get_player_choice(1, 2, "Choose")) {
      case 1:
        play_game();
        break;
      case 2:
        return;
    }
  }
}

GameManager::AgentKind GameManager::select_agent(const std::string &competitor_name) {
  std::println("\nSelect the agent for {}:", competitor_name);
  std::println("1. MCTSAgent");
  std::println("2. NetworkAgent");
  std::println("3. Human (terminal)");
  return static_cast<AgentKind>(ui.get_player_choice(1, 3, "Choose"));
}

std::string GameManager::agent_kind_name(AgentKind kind) const {
  switch (kind) {
    case AgentKind::MCTS:
      return "MCTS";
    case AgentKind::NETWORK:
      return "Network";
    case AgentKind::HUMAN:
      return "Human";
  }
  throw std::logic_error("Unknown agent kind");
}

std::string GameManager::competitor_label(const Competitor &competitor) const {
  const char *color_name = competitor.color == Utils::BLACK ? "Black" : "White";
  return std::format("{} ({} - {})", competitor.name, color_name, agent_kind_name(competitor.kind));
}

GameManager::Competitor GameManager::create_competitor(const std::string &name, Utils::STONE_COLOR color,
                                                       AgentKind kind, const Utils::Board &initial_board) {
  std::unique_ptr<Agent> agent;
  switch (kind) {
    case AgentKind::MCTS:
      agent = std::make_unique<MCTS::MCTSAgent>(initial_board, Utils::BLACK);
      break;
    case AgentKind::NETWORK:
      agent = std::make_unique<NetworkAgent>(initial_board, Utils::BLACK);
      break;
    case AgentKind::HUMAN:
      agent = std::make_unique<HumanAgent>(initial_board, Utils::BLACK);
      break;
  }
  return {name, color, kind, std::move(agent)};
}

GameManager::Competitor &GameManager::competitor_for_color(Competitor &first, Competitor &second,
                                                           Utils::STONE_COLOR color) const {
  if (first.color == color) {
    return first;
  }
  if (second.color == color) {
    return second;
  }
  throw std::logic_error("No competitor is assigned to the requested color");
}

bool GameManager::is_legal_move(const Utils::Board &board, int move_idx, Utils::STONE_COLOR color) const {
  if (move_idx < 0 || move_idx >= Config::BOARD_SQUARES) {
    return false;
  }
  const auto [row, col] = Utils::index_to_coordinate(move_idx);
  if (board[row][col] != Utils::EMPTY) {
    return false;
  }
  if (color == Utils::BLACK) {
    ForbidChecker forbidden(board);
    return !forbidden.isForbidden(move_idx);
  }
  return true;
}

int GameManager::choose_opening_move(Competitor &opener, const Utils::Board &board, Utils::STONE_COLOR color,
                                     int radius) {
  const int center = Config::BOARD_SIZE / 2;
  if (opener.kind == AgentKind::HUMAN) {
    while (true) {
      opener.agent->generate_next_move();
      const int move_idx = opener.agent->next_move_idx();
      if (move_idx < 0) {
        return -1;
      }
      if (!is_legal_move(board, move_idx, color)) {
        std::println("That opening move is occupied, forbidden, or outside the board. Try again.");
        continue;
      }
      const auto [row, col] = Utils::index_to_coordinate(move_idx);
      if (std::abs(row - center) > radius || std::abs(col - center) > radius) {
        std::println("That move is outside the required central {}x{} opening area. Try again.", radius * 2 + 1,
                     radius * 2 + 1);
        continue;
      }
      return move_idx;
    }
  }

  Network::ResultType evaluation;
  auto &[policy, value] = evaluation;
  Network::InferEngine::getInstance().evalSync(board, color, policy, value);
  int best_move = -1;
  float best_policy = -std::numeric_limits<float>::infinity();
  std::optional<ForbidChecker> forbidden;
  if (color == Utils::BLACK) {
    forbidden.emplace(board);
  }
  for (int move_idx = 0; move_idx < Config::BOARD_SQUARES; ++move_idx) {
    const auto [row, col] = Utils::index_to_coordinate(move_idx);
    if (std::abs(row - center) > radius || std::abs(col - center) > radius || board[row][col] != Utils::EMPTY ||
        (forbidden && forbidden->isForbidden(move_idx))) {
      continue;
    }
    if (policy[move_idx] > best_policy) {
      best_policy = policy[move_idx];
      best_move = move_idx;
    }
  }
  if (best_move < 0) {
    throw std::runtime_error("No legal move is available in the required opening area");
  }
  return best_move;
}

std::vector<int> GameManager::get_fifth_move_candidates(Competitor &black, const Utils::Board &board) {
  static constexpr size_t CANDIDATE_COUNT = 2;
  std::vector<int> candidates;
  candidates.reserve(CANDIDATE_COUNT);

  const auto is_symmetric_to_offer = [&candidates](int move_idx) {
    const auto [row, col] = Utils::index_to_coordinate(move_idx);
    return std::any_of(candidates.begin(), candidates.end(), [row, col](int candidate) {
      const auto [other_row, other_col] = Utils::index_to_coordinate(candidate);
      return row + other_row == Config::BOARD_SIZE - 1 && col + other_col == Config::BOARD_SIZE - 1;
    });
  };

  if (black.kind == AgentKind::HUMAN) {
    while (candidates.size() < CANDIDATE_COUNT) {
      black.agent->generate_next_move();
      const int move_idx = black.agent->next_move_idx();
      if (move_idx < 0) {
        return {};
      }
      if (!is_legal_move(board, move_idx, Utils::BLACK)) {
        std::println("That is not a legal Black fifth-move option. Try again.");
        continue;
      }
      if (is_symmetric_to_offer(move_idx)) {
        std::println("The offered fifth moves cannot be centrally symmetric. Choose another.");
        continue;
      }
      candidates.push_back(move_idx);
    }
    return candidates;
  }

  Network::ResultType evaluation;
  auto &[policy, value] = evaluation;
  Network::InferEngine::getInstance().evalSync(board, Utils::BLACK, policy, value);
  std::vector<std::pair<int, float>> policy_moves;
  policy_moves.reserve(Config::BOARD_SQUARES);
  ForbidChecker forbidden(board);
  for (int move_idx = 0; move_idx < Config::BOARD_SQUARES; ++move_idx) {
    const auto [row, col] = Utils::index_to_coordinate(move_idx);
    if (board[row][col] == Utils::EMPTY && !forbidden.isForbidden(move_idx)) {
      policy_moves.emplace_back(move_idx, policy[move_idx]);
    }
  }
  std::sort(policy_moves.begin(), policy_moves.end(),
            [](const auto &left, const auto &right) { return left.second > right.second; });
  for (const auto &[move_idx, _] : policy_moves) {
    if (!is_symmetric_to_offer(move_idx)) {
      candidates.push_back(move_idx);
      if (candidates.size() == CANDIDATE_COUNT) {
        break;
      }
    }
  }
  if (candidates.size() != CANDIDATE_COUNT) {
    throw std::runtime_error("Could not generate two non-symmetrical legal fifth-move options");
  }
  return candidates;
}

int GameManager::choose_fifth_move(Competitor &white, const Utils::Board &board, const std::vector<int> &candidates) {
  if (white.kind == AgentKind::HUMAN) {
    std::println("Choose one of Black's fifth-move options:");
    for (size_t i = 0; i < candidates.size(); ++i) {
      const auto [row, col] = Utils::index_to_coordinate(candidates[i]);
      std::println("{}. {}{}", i + 1, static_cast<char>('A' + col), row + 1);
    }
    const int choice = ui.get_player_choice(1, static_cast<int>(candidates.size()), "Choose");
    return candidates[choice - 1];
  }

  int best_move = candidates.front();
  float best_value = -std::numeric_limits<float>::infinity();
  for (int candidate : candidates) {
    Utils::Board candidate_board = board;
    const auto [row, col] = Utils::index_to_coordinate(candidate);
    candidate_board[row][col] = Utils::BLACK;
    Network::ResultType evaluation;
    auto &[policy, value] = evaluation;
    Network::InferEngine::getInstance().evalSync(candidate_board, Utils::WHITE, policy, value);
    if (value > best_value) {
      best_value = value;
      best_move = candidate;
    }
  }
  return best_move;
}

void GameManager::apply_move(Competitor &first, Competitor &second, int move_idx) const {
  first.agent->apply_move(move_idx);
  second.agent->apply_move(move_idx);
}

void GameManager::play_game() {
  const AgentKind first_kind = select_agent("Competitor 1 (opening proposer)");
  const AgentKind second_kind = select_agent("Competitor 2 (color chooser)");
  Utils::Board initial_board{};

  auto first = create_competitor("Competitor 1", Utils::BLACK, first_kind, initial_board);
  auto second = create_competitor("Competitor 2", Utils::WHITE, second_kind, initial_board);
  std::println("\n{} is {}.", first.name, agent_kind_name(first.kind));
  std::println("{} is {}.", second.name, agent_kind_name(second.kind));
  std::println("\n{} proposes the opening; {} chooses colors.", first.name, second.name);

  const int center = Config::BOARD_SIZE / 2;
  const int first_move = Utils::coordinate_to_index({center, center});
  apply_move(first, second, first_move);
  std::println("{} played {}{}.", competitor_label(first), static_cast<char>('A' + center), center + 1);
  print_board(first.agent->last_move_board(), first_move);
  print_win_rates(first, second, std::nullopt, false);

  for (int move_number = 2; move_number <= 3; ++move_number) {
    const auto color = move_number == 2 ? Utils::WHITE : Utils::BLACK;
    const int radius = move_number == 2 ? 1 : 2;
    const int move_idx = choose_opening_move(first, first.agent->last_move_board(), color, radius);
    if (move_idx < 0) {
      std::println("{} resigns during the opening. {} wins.", first.name, second.name);
      print_win_rates(first, second, Utils::WHITE, false);
      return;
    }
    apply_move(first, second, move_idx);
    const auto [row, col] = Utils::index_to_coordinate(move_idx);
    std::println("{} played {}{} as part of the opening.", competitor_label(first), static_cast<char>('A' + col),
                 row + 1);
    print_board(first.agent->last_move_board(), move_idx);
    print_win_rates(first, second, std::nullopt, false);
  }

  bool swap_colors = false;
  if (second.kind == AgentKind::HUMAN) {
    std::println("{} may choose either color:", second.name);
    std::println("1. Black");
    std::println("2. White");
    swap_colors = ui.get_player_choice(1, 2, "Choose") == 1;
  } else {
    const float white_win_rate = second.agent->get_win_rate();
    swap_colors = white_win_rate < 0.5f;
    std::println("{} chooses {} (estimated White win rate: {:.1f}%).", second.name, swap_colors ? "Black" : "White",
                 white_win_rate * 100.0f);
  }
  if (swap_colors) {
    std::swap(first.color, second.color);
  }
  std::println("Final colors: {} is {}; {} is {}.", first.name, first.color == Utils::BLACK ? "Black" : "White",
               second.name, second.color == Utils::BLACK ? "Black" : "White");

  Utils::STONE_COLOR current_player = Utils::WHITE;
  int move_count = 3;
  while (move_count < Config::BOARD_SQUARES) {
    if (move_count == 4 && current_player == Utils::BLACK) {
      Competitor &black = competitor_for_color(first, second, Utils::BLACK);
      Competitor &white = competitor_for_color(first, second, Utils::WHITE);
      const auto candidates = get_fifth_move_candidates(black, black.agent->last_move_board());
      if (candidates.empty()) {
        std::println("{} resigns while offering the fifth move. {} wins.", black.name, white.name);
        print_win_rates(first, second, Utils::WHITE, false);
        return;
      }
      const int selected_move = choose_fifth_move(white, black.agent->last_move_board(), candidates);
      apply_move(first, second, selected_move);
      ++move_count;
      const auto [row, col] = Utils::index_to_coordinate(selected_move);
      std::println("{} offered {}{}; {} selected it.", competitor_label(black), static_cast<char>('A' + col), row + 1,
                   competitor_label(white));
      print_board(first.agent->last_move_board(), selected_move);
      if (is_winning_move(first.agent->last_move_board(), selected_move, Utils::BLACK)) {
        std::println("{} wins!", black.name);
        print_win_rates(first, second, Utils::BLACK, false);
        return;
      }
      print_win_rates(first, second, std::nullopt, false);
      current_player = Utils::WHITE;
      continue;
    }

    Competitor &competitor = competitor_for_color(first, second, current_player);
    competitor.agent->generate_next_move();
    const int move_idx = competitor.agent->next_move_idx();

    if (move_idx < 0) {
      if (competitor.kind != AgentKind::HUMAN) {
        throw std::runtime_error(competitor.name + " returned no move");
      }
      const auto winner = current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK;
      std::println("{} resigns. {} wins.", competitor.name, competitor_for_color(first, second, winner).name);
      print_win_rates(first, second, winner, false);
      return;
    }

    if (move_idx >= Config::BOARD_SQUARES) {
      if (competitor.kind != AgentKind::HUMAN) {
        throw std::runtime_error(competitor.name + " returned a move outside the board");
      }
      std::println("That coordinate is outside the board. Try again.");
      continue;
    }

    const Utils::Board &board = first.agent->last_move_board();
    const auto [row, col] = Utils::index_to_coordinate(move_idx);
    if (board[row][col] != Utils::EMPTY) {
      if (competitor.kind != AgentKind::HUMAN) {
        throw std::runtime_error(competitor.name + " selected an occupied position");
      }
      std::println("That position is already occupied. Try again.");
      continue;
    }

    if (current_player == Utils::BLACK) {
      ForbidChecker forbidden(board);
      if (forbidden.isForbidden(move_idx)) {
        if (competitor.kind != AgentKind::HUMAN) {
          throw std::runtime_error(competitor.name + " selected a forbidden move for Black");
        }
        std::println("That move is forbidden for Black. Try again.");
        continue;
      }
    }

    apply_move(first, second, move_idx);
    ++move_count;

    const char column = static_cast<char>('A' + col);
    std::println("{} played {}{}.", competitor_label(competitor), column, row + 1);
    print_board(first.agent->last_move_board(), move_idx);

    if (is_winning_move(first.agent->last_move_board(), move_idx, current_player)) {
      std::println("{} wins!", competitor.name);
      print_win_rates(first, second, current_player, false);
      return;
    }

    if (move_count == Config::BOARD_SQUARES) {
      std::println("The game is a draw.");
      print_win_rates(first, second, std::nullopt, true);
      return;
    }

    print_win_rates(first, second, std::nullopt, false);
    current_player = current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK;
  }
}

bool GameManager::is_winning_move(const Utils::Board &board, int move_idx, Utils::STONE_COLOR color) const {
  const auto [row, col] = Utils::index_to_coordinate(move_idx);
  static constexpr int directions[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

  for (const auto &direction : directions) {
    int count = 1;
    for (int sign : {-1, 1}) {
      int next_row = row + sign * direction[0];
      int next_col = col + sign * direction[1];
      while (next_row >= 0 && next_row < Config::BOARD_SIZE && next_col >= 0 && next_col < Config::BOARD_SIZE &&
             board[next_row][next_col] == color) {
        ++count;
        next_row += sign * direction[0];
        next_col += sign * direction[1];
      }
    }
    if (count >= 5) {
      return true;
    }
  }
  return false;
}

void GameManager::print_board(const Utils::Board &board, int last_move_idx) const {
  std::print("     ");
  for (int col = 0; col < Config::BOARD_SIZE; ++col) {
    std::print("{:2} ", static_cast<char>('A' + col));
  }
  std::println();

  for (int row = 0; row < Config::BOARD_SIZE; ++row) {
    std::print("{:2}  ", row + 1);
    for (int col = 0; col < Config::BOARD_SIZE; ++col) {
      const char cell = board[row][col] == Utils::BLACK ? 'X' : board[row][col] == Utils::WHITE ? 'O' : '.';
      if (row * Config::BOARD_SIZE + col == last_move_idx) {
        std::print(" \x1b[31m{}\x1b[0m ", cell);
      } else {
        std::print(" {} ", cell);
      }
    }
    std::println(" {:2}", row + 1);
  }
  std::print("     ");
  for (int col = 0; col < Config::BOARD_SIZE; ++col) {
    std::print("{:2} ", static_cast<char>('A' + col));
  }
  std::println("\n");
}

void GameManager::print_win_rates(const Competitor &first, const Competitor &second,
                                  std::optional<Utils::STONE_COLOR> winner, bool draw) const {
  std::println("Win-rate estimates: {} {} | {} {}", competitor_label(first), format_win_rate(first, winner, draw),
               competitor_label(second), format_win_rate(second, winner, draw));
}

std::string GameManager::format_win_rate(const Competitor &competitor, std::optional<Utils::STONE_COLOR> winner,
                                         bool draw) const {
  if (winner.has_value()) {
    return *winner == competitor.color ? "100.0%" : "0.0%";
  }
  if (draw) {
    return "50.0%";
  }
  if (!competitor.agent->has_win_rate()) {
    return "N/A (human)";
  }

  float rate = competitor.agent->get_win_rate();
  if (competitor.agent->get_current_player() != competitor.color) {
    rate = 1.0f - rate;
  }
  return std::format("{:.1f}%", std::clamp(rate, 0.0f, 1.0f) * 100.0f);
}
