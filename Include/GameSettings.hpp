#pragma once

#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

class GameSettings {
public:
  using SettingValue = std::variant<int, float, std::string>;

  GameSettings();

  // Getters for type-safe access
  int getInt(const std::string &key) const;
  float getFloat(const std::string &key) const;
  const std::string &getString(const std::string &key) const;

  // Setters
  void set(const std::string &key, SettingValue value);

  // Get all settings
  const std::vector<std::string> &getSettingOrder() const;
  const SettingValue &getSettingValue(const std::string &key) const;
  const std::unordered_map<std::string, SettingValue> &getSettings() const;

  void saveToFile(const std::string &filename = "game_settings.txt");
  void loadFromFile(const std::string &filename = "game_settings.txt");

private:
  std::unordered_map<std::string, SettingValue> settings;
  std::vector<std::string> setting_order;
};
