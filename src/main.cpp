#include "GameManager.hpp"
#include <cstdio>
#include <exception>

int main() {
  try {
    GameManager game;
    game.run();
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Unhandled exception: %s\n", error.what());
    std::fflush(stderr);
    return 1;
  } catch (...) {
    std::fprintf(stderr, "Unhandled unknown exception\n");
    std::fflush(stderr);
    return 1;
  }
}
