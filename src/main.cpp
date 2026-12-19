#include "GameManager.hpp"
#include "dispatcher.hpp"
#include <cstdio>
#include <exception>

int main() {
  try {
    auto &dispatcher = InferenceDispatcher::getInstance();
    dispatcher.start();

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
