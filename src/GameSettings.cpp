#include "GameSettings.hpp"
#include <algorithm>
#include <fstream>

GameSettings::GameSettings() {
  // clang-format off
  settings = {
      {"AI name", std::string("AI")},
      {"C_PUCT value", 2.0f},
      {"Player name", std::string("Player")},
      {"Thread count", 4},
      {"Thinking time (ms)", 1000},
      {"MCTS simulations per move", 10000}
  }; // clang-format on

  // Set order based on lexicographical sorting of keys
  setting_order.clear();
  for (const auto &[key, value] : settings) {
    setting_order.push_back(key);
  }
  std::sort(setting_order.begin(), setting_order.end());
}

int GameSettings::getInt(const std::string &key) const { return std::get<int>(settings.at(key)); }

float GameSettings::getFloat(const std::string &key) const { return std::get<float>(settings.at(key)); }

const std::string &GameSettings::getString(const std::string &key) const {
  return std::get<std::string>(settings.at(key));
}

void GameSettings::set(const std::string &key, SettingValue value) {
  if (settings.count(key)) {
    settings[key] = value;
  }
}

const std::vector<std::string> &GameSettings::getSettingOrder() const { return setting_order; }

const GameSettings::SettingValue &GameSettings::getSettingValue(const std::string &key) const {
  return settings.at(key);
}

const std::unordered_map<std::string, GameSettings::SettingValue> &GameSettings::getSettings() const {
  return settings;
}

void GameSettings::saveToFile(const std::string &filename) {
  std::ofstream file(filename);
  if (file.is_open()) {
    for (const auto &key : setting_order) {
      std::visit([&file](auto &&arg) { file << arg << std::endl; }, settings.at(key));
    }
    file.close();
  }
}

void GameSettings::loadFromFile(const std::string &filename) {
  std::ifstream file(filename);
  if (file.is_open()) {
    for (const auto &key : setting_order) {
      if (settings.count(key)) {
        if (std::holds_alternative<int>(settings[key])) {
          int val;
          file >> val;
          settings[key] = val;
        } else if (std::holds_alternative<float>(settings[key])) {
          float val;
          file >> val;
          settings[key] = val;
        } else if (std::holds_alternative<std::string>(settings[key])) {
          std::string val;
          file >> val;
          settings[key] = val;
        }
      }
    }
    file.close();
  }
}
