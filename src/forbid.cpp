/*
Note: this file is mainly copied from Rapfi's forbidden point finding solution and adjusted for this project's usage:
https://github.com/dhbloo/pytorch-nnue-trainer/blob/master/dataset/pipeline/forbidden_point_cpp/board.h
*/

#include "forbid.hpp"
#include "config.hpp"
#include "utils.hpp"
#include <cassert>

#define BOARD_BOUNDARY 5
#define MAX_BOARD_SIZE_BIT 5

enum Color { BLACK, WHITE, EMPTY, WALL, COLOR_NB = 2 };

constexpr Color Opponent(Color c) { return Color(c ^ 1); }

enum ForbiddenType { FORBIDDEN_NONE, DOUBLE_THREE, DOUBLE_FOUR, OVERLINE };

typedef uint16_t Pos;

constexpr Pos MakePos(int x, int y) {
  x = x + BOARD_BOUNDARY;
  y = y + BOARD_BOUNDARY;
  return (x << MAX_BOARD_SIZE_BIT) + y;
}

constexpr int CoordX(Pos pos) { return (pos >> MAX_BOARD_SIZE_BIT) - BOARD_BOUNDARY; }

constexpr int CoordY(Pos pos) { return (pos & ((1 << MAX_BOARD_SIZE_BIT) - 1)) - BOARD_BOUNDARY; }

class Board {
public:
  static constexpr int MaxBoardSize = 1 << MAX_BOARD_SIZE_BIT;
  static constexpr int MaxBoardCellCount = MaxBoardSize * MaxBoardSize;
  static constexpr int MaxRealBoardSize = MaxBoardSize - 2 * BOARD_BOUNDARY;

  Board(int width, int height);

  bool isValid(Pos pos) const { return pos < MaxBoardCellCount; }
  bool isEmpty(Pos pos) const { return get(pos) == EMPTY; }
  Color get(Pos pos) const {
    assert(isValid(pos));
    return board[pos];
  }
  void set(Pos pos, Color color) {
    assert(isValid(pos));
    assert(get(pos) != WALL);
    board[pos] = color;
  }

  ForbiddenType isForbidden(Pos pos);

private:
  Color board[MaxBoardCellCount];
  int boardWidth, boardHeight;

  // renju helpers
  enum OpenFourType {
    OF_NONE,
    OF_TRUE /*_OOOO_*/,
    OF_LONG /*O_OOO_O*/,
  };
  bool isFive(Pos pos, Color piece);
  bool isFive(Pos pos, Color piece, int iDir);
  bool isOverline(Pos pos, Color piece);
  bool isFour(Pos pos, Color piece, int iDir);
  OpenFourType isOpenFour(Pos pos, Color piece, int iDir);
  bool isOpenThree(Pos pos, Color piece, int iDir);
  bool isDoubleFour(Pos pos, Color piece);
  bool isDoubleThree(Pos pos, Color piece);
};

inline Color stone2color(Utils::STONE_COLOR stone) {
  switch (stone) {
    case Utils::BLACK:
      return BLACK;
    case Utils::WHITE:
      return WHITE;
    default:
      return EMPTY;
  }
}

typedef int16_t Direction;
const Direction DIRECTION[4] = {1, Board::MaxBoardSize - 1, Board::MaxBoardSize, Board::MaxBoardSize + 1};

Board::Board(int width, int height) : boardWidth(width), boardHeight(height) {
  for (Pos pos = 0; pos < MaxBoardCellCount; pos++) {
    int x = CoordX(pos), y = CoordY(pos);
    board[pos] = x >= 0 && x < boardWidth && y >= 0 && y < boardHeight ? EMPTY : WALL;
  }
}

ForbiddenType Board::isForbidden(Pos pos) {
  if (isDoubleThree(pos, BLACK))
    return DOUBLE_THREE;
  else if (isDoubleFour(pos, BLACK))
    return DOUBLE_FOUR;
  else if (isOverline(pos, BLACK))
    return OVERLINE;
  else
    return FORBIDDEN_NONE;
}

bool Board::isFive(Pos pos, Color piece) {
  if (board[pos] != EMPTY)
    return false;

  for (int iDir = 0; iDir < 4; iDir++) {
    if (isFive(pos, piece, iDir))
      return true;
  }
  return false;
}

bool Board::isFive(Pos pos, Color piece, int iDir) {
  if (board[pos] != EMPTY)
    return false;

  int i, j;
  int count = 1;
  for (i = 1; i < 6; i++) {
    if (board[pos - DIRECTION[iDir] * i] == piece)
      count++;
    else
      break;
  }
  for (j = 1; j < 7 - i; j++) {
    if (board[pos + DIRECTION[iDir] * j] == piece)
      count++;
    else
      break;
  }
  return count == 5;
}

bool Board::isOverline(Pos pos, Color piece) {
  if (board[pos] != EMPTY)
    return false;

  for (Direction dir : DIRECTION) {
    int i, j;
    int count = 1;
    for (i = 1; i < 6; i++) {
      if (board[pos - dir * i] == piece)
        count++;
      else
        break;
    }
    for (j = 1; j < 7 - i; j++) {
      if (board[pos + dir * j] == piece)
        count++;
      else
        break;
    }
    if (count > 5)
      return true;
  }
  return false;
}

bool Board::isFour(Pos pos, Color piece, int iDir) {
  if (board[pos] != EMPTY)
    return false;
  else if (isFive(pos, piece))
    return false;
  else if (piece == BLACK && isOverline(pos, BLACK))
    return false;
  else if (piece == BLACK || piece == WHITE) {
    bool four = false;
    set(pos, piece);

    int i, j;
    for (i = 1; i < 5; i++) {
      Pos posi = pos - DIRECTION[iDir] * i;
      if (board[posi] == piece)
        continue;
      else if (board[posi] == EMPTY && isFive(posi, piece, iDir))
        four = true;
      break;
    }
    for (j = 1; !four && j < 6 - i; j++) {
      Pos posi = pos + DIRECTION[iDir] * j;
      if (board[posi] == piece)
        continue;
      else if (board[posi] == EMPTY && isFive(posi, piece, iDir))
        four = true;
      break;
    }

    set(pos, EMPTY);
    return four;
  } else
    return false;
}

Board::OpenFourType Board::isOpenFour(Pos pos, Color piece, int iDir) {
  if (board[pos] != EMPTY)
    return OF_NONE;
  else if (isFive(pos, piece))
    return OF_NONE;
  else if (piece == BLACK && isOverline(pos, BLACK))
    return OF_NONE;
  else if (piece == BLACK || piece == WHITE) {
    set(pos, piece);

    int i, j;
    int count = 1;
    int five = 0;

    for (i = 1; i < 5; i++) {
      Pos posi = pos - DIRECTION[iDir] * i;
      if (board[posi] == piece) {
        count++;
        continue;
      } else if (board[posi] == EMPTY)
        five += isFive(posi, piece, iDir);
      break;
    }
    for (j = 1; five && j < 6 - i; j++) {
      Pos posi = pos + DIRECTION[iDir] * j;
      if (board[posi] == piece) {
        count++;
        continue;
      } else if (board[posi] == EMPTY)
        five += isFive(posi, piece, iDir);
      break;
    }

    set(pos, EMPTY);
    return five == 2 ? (count == 4 ? OF_TRUE : OF_LONG) : OF_NONE;
  } else
    return OF_NONE;
}

bool Board::isOpenThree(Pos pos, Color piece, int iDir) {
  if (board[pos] != EMPTY)
    return false;
  else if (isFive(pos, piece))
    return false;
  else if (piece == BLACK && isOverline(pos, BLACK))
    return false;
  else if (piece == BLACK || piece == WHITE) {
    bool openthree = false;
    set(pos, piece);

    int i, j;
    for (i = 1; i < 5; i++) {
      Pos posi = pos - DIRECTION[iDir] * i;
      if (board[posi] == piece)
        continue;
      else if (board[posi] == EMPTY && isOpenFour(posi, piece, iDir) == OF_TRUE && !isDoubleFour(posi, piece) &&
               !isDoubleThree(posi, piece))
        openthree = true;
      break;
    }
    for (j = 1; !openthree && j < 6 - i; j++) {
      Pos posi = pos + DIRECTION[iDir] * j;
      if (board[posi] == piece)
        continue;
      else if (board[posi] == EMPTY && isOpenFour(posi, piece, iDir) == OF_TRUE && !isDoubleFour(posi, piece) &&
               !isDoubleThree(posi, piece))
        openthree = true;
      break;
    }

    set(pos, EMPTY);
    return openthree;
  } else
    return false;
}

bool Board::isDoubleFour(Pos pos, Color piece) {
  if (board[pos] != EMPTY)
    return false;
  else if (isFive(pos, piece))
    return false;

  int nFour = 0;
  for (int iDir = 0; iDir < 4; iDir++) {
    if (isOpenFour(pos, piece, iDir) == OF_LONG)
      nFour += 2;
    else if (isFour(pos, piece, iDir))
      nFour++;

    if (nFour >= 2)
      return true;
  }

  return false;
}

bool Board::isDoubleThree(Pos pos, Color piece) {
  if (board[pos] != EMPTY)
    return false;
  else if (isFive(pos, piece))
    return false;

  int nThree = 0;
  for (int iDir = 0; iDir < 4; iDir++) {
    if (isOpenThree(pos, piece, iDir))
      nThree++;

    if (nThree >= 2)
      return true;
  }

  return false;
}

struct ForbidChecker::CheckBoard : Board {
  using Board::Board;
};

ForbidChecker::ForbidChecker(const Utils::Board &board_)
    : pboard(std::make_unique<CheckBoard>(Config::BOARD_SIZE, Config::BOARD_SIZE)) {
  for (size_t r = 0; r < Config::BOARD_SIZE; ++r) {
    for (size_t c = 0; c < Config::BOARD_SIZE; ++c) {
      pboard->set(MakePos(r, c), stone2color(board_[r][c]));
    }
  }
}

bool ForbidChecker::isForbidden(int x, int y) const { return pboard->isForbidden(MakePos(x, y)) != FORBIDDEN_NONE; }

bool ForbidChecker::isForbidden(Utils::Coord pos) const {
  auto [x, y] = pos;
  return isForbidden(x, y);
}

bool ForbidChecker::isForbidden(int index) const { return isForbidden(Utils::index_to_coordinate(index)); }

ForbidChecker::~ForbidChecker() = default;