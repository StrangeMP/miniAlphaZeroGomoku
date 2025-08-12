#pragma once

#include "utils.hpp"
#include "GameSettings.hpp"
#include <string>
#include <vector>

struct CoordinateResult {
    bool valid;
    int x, y;
    int index;
    std::string error_message;
};

class ConsoleUI {
private:
    std::string message_buffer;

public:
    enum class MainMenuChoice { START_GAME = 1, SETTINGS, EXIT };
    enum class GameSetupChoice { PLAYER_FIRST = 1, AI_FIRST };
    enum class OpeningChoice { SUSEI = 1, CHOSEI, RYUSEI, CUSTOM };

    void clear_screen();
    void print_board(const Utils::Board &board);
    MainMenuChoice show_main_menu();
    void show_settings_menu(GameSettings &settings);
    GameSetupChoice show_game_setup_menu();
    OpeningChoice show_fixed_opening_menu();
    bool ask_for_swap();
    CoordinateResult get_user_coordinate(const Utils::Board &board, const std::string &prompt);
    std::string get_user_command(Utils::STONE_COLOR player_color);
    void display_coordinate_list(const std::vector<int> &moves, const std::string &title);
    int get_player_choice(int min_val, int max_val, const std::string &prompt);
    void show_game_start_instructions();
    void show_ai_thinking();
    void show_ai_move(int move_idx, long long time_ms);
    void show_player_move(const std::string& input);
    void show_winner(Utils::STONE_COLOR winner);
    void show_draw();
    void show_final_board(const Utils::Board &board);
    void show_game_summary(double total_thinking_time);
    void show_game_record(const std::string& record, const std::string& filename);
    void wait_for_key();
    void print_message(const std::string& message);
    void add_message(const std::string& message);
    void print_buffered_messages();
    void clear_message_buffer();
    void print_board_with_messages(const Utils::Board &board);
    CoordinateResult parse_coordinate(const std::string &input);
    std::string index_to_coordinate(int index);
};
