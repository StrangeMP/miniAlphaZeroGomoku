#include "ThinkingTimer.hpp"
#include <string>

ThinkingTimer *ThinkingTimer::instance = nullptr;

ThinkingTimer::ThinkingTimer() { instance = this; }

ThinkingTimer::~ThinkingTimer() {
  stopGame();
  instance = nullptr;
}

LRESULT CALLBACK ThinkingTimer::WindowProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
  if (instance) {
    return instance->HandleWindowMessage(hwnd, msg, wParam, lParam);
  }
  return DefWindowProcW(hwnd, msg, wParam, lParam);
}

LRESULT ThinkingTimer::HandleWindowMessage(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
  switch (msg) {
  case WM_DESTROY:
    PostQuitMessage(0);
    return 0;
  case WM_PAINT: {
    PAINTSTRUCT ps;
    HDC hdc = BeginPaint(hwnd, &ps);
    RECT rect;
    GetClientRect(hwnd, &rect);
    SetBkMode(hdc, OPAQUE);
    SetTextColor(hdc, RGB(255, 255, 255));
    SetBkColor(hdc, RGB(0, 0, 0));

    auto now = std::chrono::high_resolution_clock::now();
    auto total_milliseconds = total_thinking_time.count();

    if (is_thinking) {
      auto current_thinking = std::chrono::duration_cast<std::chrono::milliseconds>(now - thinking_start_time);
      total_milliseconds = (total_thinking_time + current_thinking).count();
    }

    auto total_seconds = total_milliseconds / 1000;
    auto minutes = total_seconds / 60;
    auto seconds = total_seconds % 60;
    auto milliseconds = total_milliseconds % 1000;

    std::wstring time_text = std::to_wstring(minutes) + L":" + (seconds < 10 ? L"0" : L"") +
                             std::to_wstring(seconds) + L"." + (milliseconds < 100 ? L"0" : L"") +
                             (milliseconds < 10 ? L"0" : L"") + std::to_wstring(milliseconds);
    DrawTextW(hdc, time_text.c_str(), -1, &rect, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
    EndPaint(hwnd, &ps);
    return 0;
  }
  }
  return DefWindowProcW(hwnd, msg, wParam, lParam);
}

void ThinkingTimer::startGame() {
  running = true;
  game_start_time = std::chrono::high_resolution_clock::now();
  total_thinking_time = std::chrono::milliseconds{0};

  window_thread = std::thread([this]() {
    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(WNDCLASSEXW);
    wc.lpfnWndProc = WindowProc;
    wc.hInstance = GetModuleHandle(nullptr);
    wc.lpszClassName = L"TimerWindow";
    wc.hbrBackground = CreateSolidBrush(RGB(0, 0, 0));
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);

    RegisterClassExW(&wc);

    timer_window = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, L"TimerWindow", L"AI Thinking Time",
                                   WS_POPUP | WS_VISIBLE | WS_CAPTION, 100, 100, 200, 80, nullptr, nullptr,
                                   GetModuleHandle(nullptr), nullptr);

    MSG msg;
    while (running && GetMessage(&msg, nullptr, 0, 0)) {
      TranslateMessage(&msg);
      DispatchMessage(&msg);
    }

    if (timer_window) {
      DestroyWindow(timer_window);
      timer_window = nullptr;
    }
  });

  timer_thread = std::thread([this]() {
    while (running) {
      if (timer_window) {
        InvalidateRect(timer_window, nullptr, TRUE);
        UpdateWindow(timer_window);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }
  });
}

void ThinkingTimer::startThinking() {
  is_thinking = true;
  thinking_start_time = std::chrono::high_resolution_clock::now();
}

void ThinkingTimer::stopThinking() {
  if (is_thinking) {
    is_thinking = false;
    auto now = std::chrono::high_resolution_clock::now();
    auto current_thinking = std::chrono::duration_cast<std::chrono::milliseconds>(now - thinking_start_time);
    total_thinking_time += current_thinking;
  }
}

void ThinkingTimer::stopGame() {
  running = false;
  is_thinking = false;

  if (timer_window) {
    PostMessage(timer_window, WM_DESTROY, 0, 0);
  }

  if (timer_thread.joinable()) {
    timer_thread.join();
  }
  if (window_thread.joinable()) {
    window_thread.join();
  }
}

double ThinkingTimer::getTotalThinkingTime() {
  return total_thinking_time.count() / 1000.0;
}
