#pragma once
#include "config.hpp"
#include "utils.hpp"
#include <array>
#include <cstdint>

class ForbidChecker {
public:
  explicit ForbidChecker(const Utils::Board &board);
  bool isForbidden(Utils::Coord pos) const;
  bool isForbidden(int index) const;
  bool isForbidden(int x, int y) const;
  ~ForbidChecker();

  ForbidChecker(const ForbidChecker &) = delete;
  ForbidChecker &operator=(const ForbidChecker &) = delete;
  ForbidChecker(ForbidChecker &&) = delete;
  ForbidChecker &operator=(ForbidChecker &&) = delete;

private:
  // 15 rows + 15 cols + 29 main diagonals + 29 anti-diagonals
  static constexpr int NUM_LINES =
      Config::BOARD_SIZE + Config::BOARD_SIZE + (2 * Config::BOARD_SIZE - 1) + (2 * Config::BOARD_SIZE - 1);

  mutable std::array<uint32_t, NUM_LINES> line_black_{};
  std::array<uint32_t, NUM_LINES> line_block_{};
  int black_count_ = 0;

  void placeBlack(int idx) const noexcept;
  void removeBlack(int idx) const noexcept;
  bool isForbiddenImpl(int idx, bool reject_five) const noexcept;
};
