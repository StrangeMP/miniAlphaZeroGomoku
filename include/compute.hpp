#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <ostream>
#include <string>
#ifdef DEBUG
#include <format>
#endif

template <typename T, size_t L> struct Vec : std::array<T, L> {};

template <typename T, size_t R, size_t C> struct Matrix : Vec<Vec<T, C>, R> {};

template <typename T, size_t Channels, size_t Height, size_t Width>
struct Tensor : std::array<Matrix<T, Height, Width>, Channels> {

  using base = std::array<Matrix<T, Height, Width>, Channels>;

  using value_t = T;
  static constexpr size_t CHANNELS = Channels;
  static constexpr size_t HEIGHT = Height;
  static constexpr size_t WIDTH = Width;
  static constexpr size_t SIZE = Channels * Height * Width;
  static constexpr size_t SIZE2D = Height * Width;
};

template <typename T> constexpr T ceil_div(T numerator, T denominator) {
  return (numerator + denominator - 1) / denominator;
}