#pragma once
#include "utils.hpp"
#include <memory>

class ForbidChecker {
  struct CheckBoard;

public:
  ForbidChecker(const Utils::Board &board);
  bool isForbidden(Utils::Coord pos) const;
  bool isForbidden(int index) const;
  bool isForbidden(int x, int y) const;
  ~ForbidChecker();

private:
  std::unique_ptr<CheckBoard> pboard;
};