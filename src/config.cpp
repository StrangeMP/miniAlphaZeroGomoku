#include "config.hpp"
#include "fkYAML/node.hpp"
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>

namespace Config {
namespace {

std::mutex g_config_mutex;
Settings g_settings{};
bool g_loaded = false;

int read_int(const fkyaml::node &section, const char *key, int fallback) {
  if (!section.contains(key)) {
    return fallback;
  }
  const auto &v = section[key];
  if (!v.is_integer()) {
    throw std::runtime_error(std::string("Config key '") + key + "' must be an integer");
  }
  return static_cast<int>(v.get_value<int64_t>());
}

float read_float(const fkyaml::node &section, const char *key, float fallback) {
  if (!section.contains(key)) {
    return fallback;
  }
  const auto &v = section[key];
  if (v.is_float_number()) {
    return static_cast<float>(v.get_value<double>());
  }
  if (v.is_integer()) {
    return static_cast<float>(v.get_value<int64_t>());
  }
  throw std::runtime_error(std::string("Config key '") + key + "' must be a number");
}

std::string read_string(const fkyaml::node &section, const char *key, const std::string &fallback) {
  if (!section.contains(key)) {
    return fallback;
  }
  const auto &v = section[key];
  if (!v.is_string()) {
    throw std::runtime_error(std::string("Config key '") + key + "' must be a string");
  }
  return v.get_value<std::string>();
}

Settings parse_file(const std::filesystem::path &path) {
  std::ifstream ifs(path);
  if (!ifs) {
    throw std::runtime_error("Failed to open config file: " + path.string());
  }

  const fkyaml::node root = fkyaml::node::deserialize(ifs);
  if (!root.is_mapping()) {
    throw std::runtime_error("Top-level YAML in " + path.string() + " must be a mapping");
  }

  Settings s{};

  if (root.contains("inference") && root["inference"].is_mapping()) {
    const auto &inf = root["inference"];
    s.engine_path = read_string(inf, "engine_path", s.engine_path);
    s.max_batch_size = read_int(inf, "max_batch_size", s.max_batch_size);
    const int timeout_us = read_int(inf, "batch_timeout_us", static_cast<int>(s.batch_timeout.count()));
    s.batch_timeout = std::chrono::microseconds(timeout_us);
  }

  if (root.contains("mcts") && root["mcts"].is_mapping()) {
    const auto &mcts = root["mcts"];
    s.c_puct = read_float(mcts, "c_puct", s.c_puct);
    s.thread_count = read_int(mcts, "thread_count", s.thread_count);
    s.mcts_simulations = read_int(mcts, "mcts_simulations", s.mcts_simulations);
    s.thinking_time_ms = read_int(mcts, "thinking_time_ms", s.thinking_time_ms);
    s.max_consecutive_collisions = read_int(mcts, "max_consecutive_collisions", s.max_consecutive_collisions);
  }

  if (root.contains("ui") && root["ui"].is_mapping()) {
    const auto &ui = root["ui"];
    s.ai_name = read_string(ui, "ai_name", s.ai_name);
    s.player_name = read_string(ui, "player_name", s.player_name);
  }

  if (s.max_batch_size <= 0) {
    throw std::runtime_error("Config 'max_batch_size' must be > 0");
  }
  if (s.batch_timeout.count() < 0) {
    throw std::runtime_error("Config 'batch_timeout_us' must be >= 0");
  }
  if (s.thread_count <= 0) {
    throw std::runtime_error("Config 'thread_count' must be > 0");
  }
  if (s.mcts_simulations < 0) {
    throw std::runtime_error("Config 'mcts_simulations' must be >= 0");
  }
  if (s.max_consecutive_collisions <= 0) {
    throw std::runtime_error("Config 'max_consecutive_collisions' must be > 0");
  }
  if (s.c_puct <= 0.0f) {
    throw std::runtime_error("Config 'c_puct' must be > 0");
  }

  return s;
}

void ensure_loaded_locked() {
  if (g_loaded) {
    return;
  }
  for (const char *candidate : {"config.yaml", "../config.yaml"}) {
    if (std::filesystem::exists(candidate)) {
      g_settings = parse_file(candidate);
      g_loaded = true;
      return;
    }
  }
  std::fprintf(stderr, "[Config] Warning: config.yaml not found; using built-in defaults.\n");
  g_loaded = true;
}

} // namespace

void load(const std::string &path) {
  std::lock_guard lock(g_config_mutex);
  g_settings = parse_file(path);
  g_loaded = true;
}

const Settings &get() {
  std::lock_guard lock(g_config_mutex);
  ensure_loaded_locked();
  return g_settings;
}

} // namespace Config
