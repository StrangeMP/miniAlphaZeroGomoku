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

typedef uint16_t Pos;

constexpr Pos MakePos(int x, int y) {
  x = x + BOARD_BOUNDARY;
  y = y + BOARD_BOUNDARY;
  return (x << MAX_BOARD_SIZE_BIT) + y;
}

constexpr int CoordX(Pos pos) { return (pos >> MAX_BOARD_SIZE_BIT) - BOARD_BOUNDARY; }

constexpr int CoordY(Pos pos) { return (pos & ((1 << MAX_BOARD_SIZE_BIT) - 1)) - BOARD_BOUNDARY; }

typedef int16_t Direction;
const Direction DIRECTION[4] = {1, (1 << MAX_BOARD_SIZE_BIT) - 1, 1 << MAX_BOARD_SIZE_BIT,
                                (1 << MAX_BOARD_SIZE_BIT) + 1};

ForbidChecker::CheckBoard::CheckBoard(int width, int height) : boardWidth(width), boardHeight(height) {
  assert(width <= Config::BOARD_SIZE && height <= Config::BOARD_SIZE);
  board.fill(EMPTY);
}

bool ForbidChecker::CheckBoard::isValid(Pos pos) const { return pos < (1 << (MAX_BOARD_SIZE_BIT * 2)); }

ForbidChecker::CheckBoard::Color ForbidChecker::CheckBoard::get(Pos pos) const {
  assert(isValid(pos));
  int x = CoordX(pos), y = CoordY(pos);
  if (x < 0 || x >= boardWidth || y < 0 || y >= boardHeight)
    return WALL;
  return board[x * Config::BOARD_SIZE + y];
}

void ForbidChecker::CheckBoard::set(Pos pos, Utils::STONE_COLOR color) {
  switch (color) {
    case Utils::BLACK:
      set(pos, BLACK);
      break;
    case Utils::WHITE:
      set(pos, WHITE);
      break;
    default:
      set(pos, EMPTY);
      break;
  }
}

void ForbidChecker::CheckBoard::set(Pos pos, Color color) {
  assert(isValid(pos));
  int x = CoordX(pos), y = CoordY(pos);
  assert(x >= 0 && x < boardWidth && y >= 0 && y < boardHeight);
  assert(get(pos) != WALL);
  board[x * Config::BOARD_SIZE + y] = color;
}

bool ForbidChecker::CheckBoard::isForbidden(Pos pos) {
  if (isDoubleThree(pos, BLACK))
    return true;
  else if (isDoubleFour(pos, BLACK))
    return true;
  return isOverline(pos, BLACK);
}

bool ForbidChecker::CheckBoard::isFive(Pos pos, Color piece) {
  if (get(pos) != EMPTY)
    return false;

  for (int iDir = 0; iDir < 4; iDir++) {
    if (isFive(pos, piece, iDir))
      return true;
  }
  return false;
}

bool ForbidChecker::CheckBoard::isFive(Pos pos, Color piece, int iDir) {
  if (get(pos) != EMPTY)
    return false;

  int i, j;
  int count = 1;
  for (i = 1; i < 6; i++) {
    if (get(pos - DIRECTION[iDir] * i) == piece)
      count++;
    else
      break;
  }
  for (j = 1; j < 7 - i; j++) {
    if (get(pos + DIRECTION[iDir] * j) == piece)
      count++;
    else
      break;
  }
  return count == 5;
}

bool ForbidChecker::CheckBoard::isOverline(Pos pos, Color piece) {
  if (get(pos) != EMPTY)
    return false;

  for (Direction dir : DIRECTION) {
    int i, j;
    int count = 1;
    for (i = 1; i < 6; i++) {
      if (get(pos - dir * i) == piece)
        count++;
      else
        break;
    }
    for (j = 1; j < 7 - i; j++) {
      if (get(pos + dir * j) == piece)
        count++;
      else
        break;
    }
    if (count > 5)
      return true;
  }
  return false;
}

bool ForbidChecker::CheckBoard::isFour(Pos pos, Color piece, int iDir) {
  if (get(pos) != EMPTY)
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
      if (get(posi) == piece)
        continue;
      else if (get(posi) == EMPTY && isFive(posi, piece, iDir))
        four = true;
      break;
    }
    for (j = 1; !four && j < 6 - i; j++) {
      Pos posi = pos + DIRECTION[iDir] * j;
      if (get(posi) == piece)
        continue;
      else if (get(posi) == EMPTY && isFive(posi, piece, iDir))
        four = true;
      break;
    }

    set(pos, EMPTY);
    return four;
  } else
    return false;
}

ForbidChecker::CheckBoard::OpenFourType ForbidChecker::CheckBoard::isOpenFour(Pos pos, Color piece, int iDir) {
  if (get(pos) != EMPTY)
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
      if (get(posi) == piece) {
        count++;
        continue;
      } else if (get(posi) == EMPTY)
        five += isFive(posi, piece, iDir);
      break;
    }
    for (j = 1; five && j < 6 - i; j++) {
      Pos posi = pos + DIRECTION[iDir] * j;
      if (get(posi) == piece) {
        count++;
        continue;
      } else if (get(posi) == EMPTY)
        five += isFive(posi, piece, iDir);
      break;
    }

    set(pos, EMPTY);
    return five == 2 ? (count == 4 ? OF_TRUE : OF_LONG) : OF_NONE;
  } else
    return OF_NONE;
}

bool ForbidChecker::CheckBoard::isOpenThree(Pos pos, Color piece, int iDir) {
  if (get(pos) != EMPTY)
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
      if (get(posi) == piece)
        continue;
      else if (get(posi) == EMPTY && isOpenFour(posi, piece, iDir) == OF_TRUE && !isDoubleFour(posi, piece) &&
               !isDoubleThree(posi, piece))
        openthree = true;
      break;
    }
    for (j = 1; !openthree && j < 6 - i; j++) {
      Pos posi = pos + DIRECTION[iDir] * j;
      if (get(posi) == piece)
        continue;
      else if (get(posi) == EMPTY && isOpenFour(posi, piece, iDir) == OF_TRUE && !isDoubleFour(posi, piece) &&
               !isDoubleThree(posi, piece))
        openthree = true;
      break;
    }

    set(pos, EMPTY);
    return openthree;
  } else
    return false;
}

bool ForbidChecker::CheckBoard::isDoubleFour(Pos pos, Color piece) {
  if (get(pos) != EMPTY)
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

bool ForbidChecker::CheckBoard::isDoubleThree(Pos pos, Color piece) {
  if (get(pos) != EMPTY)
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

ForbidChecker::ForbidChecker(const Utils::Board &board_)
    : board(Config::BOARD_SIZE, Config::BOARD_SIZE) {
  for (int r = 0; r < Config::BOARD_SIZE; ++r) {
    for (int c = 0; c < Config::BOARD_SIZE; ++c) {
      board.set(MakePos(r, c), board_[r][c]);
    }
  }
}

bool ForbidChecker::isForbidden(int x, int y) const {
  return board.isForbidden(MakePos(x, y));
}

bool ForbidChecker::isForbidden(Utils::Coord pos) const {
  auto [x, y] = pos;
  return isForbidden(x, y);
}

bool ForbidChecker::isForbidden(int index) const { return isForbidden(Utils::index_to_coordinate(index)); }

ForbidChecker::~ForbidChecker() = default;