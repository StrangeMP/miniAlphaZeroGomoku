#pragma once
#include "config.hpp"
#include "utils.hpp"
#include <array>
#include <cstdint>

class ForbidChecker {
  class CheckBoard {
  public:
    CheckBoard(int width, int height);

    void set(std::uint16_t pos, Utils::STONE_COLOR color);
    bool isForbidden(std::uint16_t pos);

  private:
    enum Color : std::uint8_t { BLACK, WHITE, EMPTY, WALL, COLOR_NB = 2 };
    enum OpenFourType { OF_NONE, OF_TRUE /*_OOOO_*/, OF_LONG /*O_OOO_O*/ };

    bool isValid(std::uint16_t pos) const;
    Color get(std::uint16_t pos) const;
    void set(std::uint16_t pos, Color color);
    bool isFive(std::uint16_t pos, Color piece);
    bool isFive(std::uint16_t pos, Color piece, int iDir);
    bool isOverline(std::uint16_t pos, Color piece);
    bool isFour(std::uint16_t pos, Color piece, int iDir);
    OpenFourType isOpenFour(std::uint16_t pos, Color piece, int iDir);
    bool isOpenThree(std::uint16_t pos, Color piece, int iDir);
    bool isDoubleFour(std::uint16_t pos, Color piece);
    bool isDoubleThree(std::uint16_t pos, Color piece);

    std::array<Color, Config::BOARD_SQUARES> board;
    int boardWidth, boardHeight;
  };

public:
  ForbidChecker(const Utils::Board &board);
  bool isForbidden(Utils::Coord pos) const;
  bool isForbidden(int index) const;
  bool isForbidden(int x, int y) const;
  ~ForbidChecker();

  ForbidChecker(const ForbidChecker &) = delete;
  ForbidChecker &operator=(const ForbidChecker &) = delete;
  ForbidChecker(ForbidChecker &&) = delete;
  ForbidChecker &operator=(ForbidChecker &&) = delete;

private:
  mutable CheckBoard board;
};