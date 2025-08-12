#include "ConsoleUI.hpp"
#include "config.hpp"
#include <iostream>
#include <print>
#include <format>
#include <limits>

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

    std::print("    ");
    for (int i = 0; i < Config::BOARD_SIZE; i++) {
        std::print("{:2} ", static_cast<char>('A' + i));
    }
    std::print("\n\n");
}

void ConsoleUI::add_message(const std::string& message) {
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

void ConsoleUI::clear_message_buffer() {
    message_buffer.clear();
}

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

void ConsoleUI::show_settings_menu(GameSettings &settings) {
  while (true) {
    clear_screen();
    std::println("\n=== Settings Menu ===");
    std::println("Current settings:");

    const auto &setting_order = settings.getSettingOrder();
    const auto &setting_values = settings.getSettings();

    for (size_t i = 0; i < setting_order.size(); ++i) {
      const auto &key = setting_order[i];
      std::print("{}. {}: ", i + 1, key);
      std::visit([](auto &&arg) { std::println("{}", arg); },
                 setting_values.at(key));
    }
    std::println("{}. Return to main menu", setting_order.size() + 1);

    int choice =
        get_player_choice(1, setting_order.size() + 1, "Choose a setting to modify");

    if (choice == static_cast<int>(setting_order.size() + 1)) {
      settings.saveToFile();
      return;
    }

    const std::string &key_to_modify = setting_order[choice - 1];
    std::print("Enter new value for {}: ", key_to_modify);

    auto current_value = settings.getSettingValue(key_to_modify);
    if (std::holds_alternative<int>(current_value)) {
      int new_val;
      std::cin >> new_val;
      settings.set(key_to_modify, new_val);
    } else if (std::holds_alternative<float>(current_value)) {
      float new_val;
      std::cin >> new_val;
      settings.set(key_to_modify, new_val);
    } else if (std::holds_alternative<std::string>(current_value)) {
      std::string new_val;
      std::cin >> new_val;
      settings.set(key_to_modify, new_val);
    }
  }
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
    std::println("- Pass: Enter 'pass'");
    std::println("- Undo: Enter 'undo'");
    std::println("- Quit: Enter 'quit'\n");
}

void ConsoleUI::show_ai_thinking() {
    add_message("AI is thinking...");
}

void ConsoleUI::show_ai_move(int move_idx, long long time_ms) {
    if (move_idx == Config::BOARD_SQUARES) {
        add_message("AI chose to pass");
    } else {
        int r = move_idx / Config::BOARD_SIZE;
        int c = move_idx % Config::BOARD_SIZE;
        char col = 'A' + c;
        add_message(std::format("AI placed stone: {}{} | Time: {}ms", col, r + 1, time_ms));
    }
}

void ConsoleUI::show_player_move(const std::string& input) {
    if (input == "pass") {
        add_message("You chose to pass");
    } else {
        add_message(std::format("You placed stone: {}", input));
    }
}

void ConsoleUI::show_winner(Utils::STONE_COLOR winner) {
    clear_screen();
    std::string winner_str = (winner == Utils::BLACK ? "Black" : "White");
    std::println("{} wins!", winner_str);
}

void ConsoleUI::show_draw() {
    std::println("Game is a draw!");
}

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

void ConsoleUI::show_game_record(const std::string& record, const std::string& filename) {
    std::println("\n=== Game Record ===");
    std::println("{}", record);
    std::println("\nGame record saved to: {}", filename);
}

void ConsoleUI::wait_for_key() {
    std::println("\nPress any key to return to main menu...");
    std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::cin.get();
}

void ConsoleUI::print_message(const std::string& message) {
    std::println("{}", message);
}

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
        return "PASS";
    }
    int r = index / Config::BOARD_SIZE;
    int c = index % Config::BOARD_SIZE;
    char col = 'A' + c;
    return std::string(1, col) + std::to_string(r + 1);
}
