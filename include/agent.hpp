#pragma once

#include "utils.hpp"
#include <charconv>
#include <cctype>
#include <iostream>
#include <stdexcept>
#include <string>

class Agent {
public:
  virtual ~Agent() = default;

  virtual const Utils::Board &last_move_board() const = 0;
  virtual void apply_move(int move_idx) = 0;
  virtual void generate_next_move() = 0;
  virtual int next_move_idx() const = 0;
  virtual float get_win_rate() const = 0;
  virtual Utils::STONE_COLOR get_current_player() const = 0;
  virtual bool has_win_rate() const { return true; }
};

class HumanAgent : public Agent {
  Utils::Board current_board;
  Utils::STONE_COLOR current_player;
  int cached_next_move = -1;

public:
  HumanAgent(const Utils::Board &initial_board, Utils::STONE_COLOR player_color)
      : current_board(initial_board), current_player(player_color) {}

  const Utils::Board &last_move_board() const override { return current_board; }

  void apply_move(int move_idx) override {
    if (move_idx < 0 || move_idx >= Config::BOARD_SQUARES) {
      throw std::out_of_range("Human move index is outside the board");
    }
    const auto [row, col] = Utils::index_to_coordinate(move_idx);
    if (current_board[row][col] != Utils::EMPTY) {
      throw std::invalid_argument("Human move is on an occupied position");
    }
    current_board[row][col] = current_player;
    current_player = current_player == Utils::BLACK ? Utils::WHITE : Utils::BLACK;
    cached_next_move = -1;
  }

  void generate_next_move() override {
    while (true) {
      std::cout << "Your move (A1-O15, or 'quit' to resign): " << std::flush;
      std::string input;
      if (!(std::cin >> input)) {
        throw std::runtime_error("Failed to read the human player's move");
      }

      if (input == "quit" || input == "QUIT" || input == "Quit") {
        cached_next_move = -1;
        return;
      }
      if (input.size() < 2) {
        std::cout << "Invalid coordinate. Use a column letter and row number, such as H8.\n";
        continue;
      }

      const auto column = static_cast<char>(std::toupper(static_cast<unsigned char>(input[0])));
      const int col = column - 'A';
      int row = 0;
      const char *row_begin = input.data() + 1;
      const char *row_end = input.data() + input.size();
      const auto [parsed_end, error] = std::from_chars(row_begin, row_end, row);
      if (error != std::errc{} || parsed_end != row_end || col < 0 || col >= Config::BOARD_SIZE ||
          row < 1 || row > Config::BOARD_SIZE) {
        std::cout << "Invalid coordinate. Use a column letter and row number, such as H8.\n";
        continue;
      }

      cached_next_move = Utils::coordinate_to_index({row - 1, col});
      return;
    }
  }

  int next_move_idx() const override { return cached_next_move; }
  float get_win_rate() const override { return 0.5f; }
  Utils::STONE_COLOR get_current_player() const override { return current_player; }
  bool has_win_rate() const override { return false; }
};
