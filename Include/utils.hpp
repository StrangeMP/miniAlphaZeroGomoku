#pragma once
#include "compute.hpp"
#include "config.hpp"
#include <utility>
namespace Utils {
enum STONE_COLOR { EMPTY = 0, BLACK = 1, WHITE = -1 };
using Board = Matrix<Utils::STONE_COLOR, Config::BOARD_SIZE, Config::BOARD_SIZE>;
using Coord = std::pair<int, int>;

inline Utils::Coord index_to_coordinate(int index) { return {index / Config::BOARD_SIZE, index % Config::BOARD_SIZE}; }

inline int coordinate_to_index(Utils::Coord coord) { return coord.first * Config::BOARD_SIZE + coord.second; }
} // namespace Utils
