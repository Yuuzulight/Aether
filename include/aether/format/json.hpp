#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "aether/core/status.hpp"

namespace aether {

struct JsonValue;
using JsonArray = std::vector<JsonValue>;
using JsonObject = std::map<std::string, JsonValue, std::less<>>;

struct JsonValue {
  using Variant = std::variant<std::nullptr_t, bool, int64_t, double, std::string, JsonArray, JsonObject>;
  Variant value = nullptr;

  bool is_null() const { return std::holds_alternative<std::nullptr_t>(value); }
  bool is_bool() const { return std::holds_alternative<bool>(value); }
  bool is_int() const { return std::holds_alternative<int64_t>(value); }
  bool is_double() const { return std::holds_alternative<double>(value); }
  bool is_number() const { return is_int() || is_double(); }
  bool is_string() const { return std::holds_alternative<std::string>(value); }
  bool is_array() const { return std::holds_alternative<JsonArray>(value); }
  bool is_object() const { return std::holds_alternative<JsonObject>(value); }

  bool as_bool(bool def = false) const {
    return is_bool() ? std::get<bool>(value) : def;
  }

  int64_t as_int(int64_t def = 0) const {
    if (is_int()) return std::get<int64_t>(value);
    if (is_double()) return static_cast<int64_t>(std::get<double>(value));
    return def;
  }

  double as_double(double def = 0.0) const {
    if (is_double()) return std::get<double>(value);
    if (is_int()) return static_cast<double>(std::get<int64_t>(value));
    return def;
  }

  const std::string& as_string() const {
    static const std::string kEmpty;
    return is_string() ? std::get<std::string>(value) : kEmpty;
  }

  const JsonArray& as_array() const {
    static const JsonArray kEmpty;
    return is_array() ? std::get<JsonArray>(value) : kEmpty;
  }

  const JsonObject& as_object() const {
    static const JsonObject kEmpty;
    return is_object() ? std::get<JsonObject>(value) : kEmpty;
  }

  const JsonValue* get(std::string_view key) const {
    if (!is_object()) return nullptr;
    const auto& obj = std::get<JsonObject>(value);
    const auto it = obj.find(key);
    return it == obj.end() ? nullptr : &it->second;
  }
};

// Depth-limited (max_depth = 64) RFC 8259 JSON parser.
Result<JsonValue> parse_json(std::string_view input, size_t max_depth = 64);

std::string json_escape(std::string_view s);

}  // namespace aether
