#pragma once

#include "utils.hpp"

template <typename Derived> struct Agent {
  const Utils::Board &last_move_board() const { return static_cast<const Derived *>(this)->last_move_board(); }

  void apply_move(int move_idx) { static_cast<Derived *>(this)->apply_move(move_idx); }

  void undo_last_move() { static_cast<Derived *>(this)->undo_last_move(); }

  void generate_next_move() { static_cast<Derived *>(this)->generate_next_move(); }

  int next_move_idx() const { return static_cast<Derived *>(this)->next_move_idx(); }

  float get_win_rate() const { return static_cast<Derived *>(this)->get_win_rate(); }

  Utils::STONE_COLOR get_current_player() const { return static_cast<const Derived *>(this)->get_current_player(); }
};
