#pragma once

#include <atomic>
#include <chrono>
#include <thread>
#include <windows.h>

class ThinkingTimer {
private:
  std::atomic<bool> running{false};
  std::thread timer_thread;
  std::chrono::high_resolution_clock::time_point game_start_time;
  std::chrono::milliseconds total_thinking_time{0};
  std::atomic<bool> is_thinking{false};
  std::chrono::high_resolution_clock::time_point thinking_start_time;
  HWND timer_window = nullptr;
  std::thread window_thread;

  static ThinkingTimer *instance;

  static LRESULT CALLBACK WindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);
  LRESULT HandleWindowMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam);

public:
  ThinkingTimer();
  ~ThinkingTimer();
  void startGame();
  void startThinking();
  void stopThinking();
  void stopGame();
  double getTotalThinkingTime();
};
