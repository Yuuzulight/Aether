#include "aether/format/json.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace aether {

namespace {

class JsonParser {
 public:
  JsonParser(std::string_view input, size_t max_depth)
      : input_(input), max_depth_(max_depth) {}

  Result<JsonValue> parse() {
    skip_ws();
    auto val = parse_value(0);
    if (!val) return val.status();
    skip_ws();
    if (pos_ != input_.size()) {
      return error("Unexpected trailing characters after JSON root");
    }
    return val;
  }

 private:
  Status error(const std::string& msg) const {
    return Status::err(ErrorCode::ParseError, msg + " at offset " + std::to_string(pos_));
  }

  void skip_ws() {
    while (pos_ < input_.size()) {
      const char c = input_[pos_];
      if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  static void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
      out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
      out.push_back(static_cast<char>(0xC0u | ((cp >> 6) & 0x1Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
      out.push_back(static_cast<char>(0xE0u | ((cp >> 12) & 0x0Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
      out.push_back(static_cast<char>(0xF0u | ((cp >> 18) & 0x07u)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
      out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
  }

  Result<uint32_t> parse_hex4() {
    if (pos_ + 4 > input_.size()) {
      return error("Truncated \\uXXXX escape");
    }
    uint32_t v = 0;
    for (size_t i = 0; i < 4; ++i) {
      const char c = input_[pos_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
      else return error("Invalid hex digit in \\uXXXX escape");
    }
    return v;
  }

  Result<std::string> parse_string() {
    if (pos_ >= input_.size() || input_[pos_] != '"') {
      return error("Expected '\"'");
    }
    ++pos_;
    std::string out;
    while (pos_ < input_.size()) {
      const char c = input_[pos_++];
      if (c == '"') return out;
      if (static_cast<unsigned char>(c) < 0x20u) {
        return error("Unescaped control character in JSON string");
      }
      if (c != '\\') {
        out.push_back(c);
        continue;
      }
      if (pos_ >= input_.size()) return error("Unterminated escape in JSON string");
      const char esc = input_[pos_++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          auto h1 = parse_hex4();
          if (!h1) return h1.status();
          uint32_t cp = h1.value();
          if (cp >= 0xD800u && cp <= 0xDBFFu) {
            if (pos_ + 2 > input_.size() || input_[pos_] != '\\' || input_[pos_ + 1] != 'u') {
              return error("Missing low surrogate after high surrogate");
            }
            pos_ += 2;
            auto h2 = parse_hex4();
            if (!h2) return h2.status();
            const uint32_t low = h2.value();
            if (low < 0xDC00u || low > 0xDFFFu) {
              return error("Invalid low surrogate code unit");
            }
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
          } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
            return error("Unexpected unpaired low surrogate");
          }
          append_utf8(out, cp);
          break;
        }
        default:
          return error("Invalid JSON escape sequence");
      }
    }
    return error("Unterminated JSON string");
  }

  Result<JsonValue> parse_number() {
    const size_t start = pos_;
    if (input_[pos_] == '-') ++pos_;
    if (pos_ >= input_.size()) return error("Invalid JSON number");
    if (input_[pos_] == '0') {
      ++pos_;
      if (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        return error("Leading zero in JSON number");
      }
    } else if (std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
      while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        ++pos_;
      }
    } else {
      return error("Invalid JSON number");
    }

    bool is_float = false;
    if (pos_ < input_.size() && input_[pos_] == '.') {
      is_float = true;
      ++pos_;
      if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        return error("Expected digit after decimal point");
      }
      while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        ++pos_;
      }
    }
    if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
      is_float = true;
      ++pos_;
      if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) ++pos_;
      if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        return error("Expected exponent digit");
      }
      while (pos_ < input_.size() && std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
        ++pos_;
      }
    }

    const std::string_view token = input_.substr(start, pos_ - start);
    if (!is_float) {
      int64_t i64 = 0;
      const auto res = std::from_chars(token.data(), token.data() + token.size(), i64);
      if (res.ec == std::errc{} && res.ptr == token.data() + token.size()) {
        return JsonValue{i64};
      }
    }
    // Fallback to strtod for floating-point or out-of-range integers.
    std::string tmp(token);
    char* end_ptr = nullptr;
    const double d = std::strtod(tmp.c_str(), &end_ptr);
    if (end_ptr != tmp.c_str() + tmp.size() || !std::isfinite(d)) {
      return error("Number out of finite range");
    }
    return JsonValue{d};
  }

  Result<JsonValue> parse_value(size_t depth) {
    if (depth > max_depth_) {
      return error("JSON nesting depth exceeded maximum limit");
    }
    skip_ws();
    if (pos_ >= input_.size()) return error("Unexpected end of JSON input");
    const char c = input_[pos_];
    if (c == '"') {
      auto s = parse_string();
      if (!s) return s.status();
      return JsonValue{std::move(s.value())};
    }
    if (c == '{') {
      ++pos_;
      skip_ws();
      JsonObject obj;
      if (pos_ < input_.size() && input_[pos_] == '}') {
        ++pos_;
        return JsonValue{std::move(obj)};
      }
      for (;;) {
        skip_ws();
        auto key = parse_string();
        if (!key) return key.status();
        skip_ws();
        if (pos_ >= input_.size() || input_[pos_] != ':') return error("Expected ':' in JSON object");
        ++pos_;
        auto val = parse_value(depth + 1);
        if (!val) return val.status();
        if (!obj.emplace(std::move(key.value()), std::move(val.value())).second)
          return error("Duplicate JSON object member");
        skip_ws();
        if (pos_ >= input_.size()) return error("Unterminated JSON object");
        if (input_[pos_] == '}') {
          ++pos_;
          return JsonValue{std::move(obj)};
        }
        if (input_[pos_] != ',') return error("Expected ',' or '}' in JSON object");
        ++pos_;
      }
    }
    if (c == '[') {
      ++pos_;
      skip_ws();
      JsonArray arr;
      if (pos_ < input_.size() && input_[pos_] == ']') {
        ++pos_;
        return JsonValue{std::move(arr)};
      }
      for (;;) {
        auto val = parse_value(depth + 1);
        if (!val) return val.status();
        arr.push_back(std::move(val.value()));
        skip_ws();
        if (pos_ >= input_.size()) return error("Unterminated JSON array");
        if (input_[pos_] == ']') {
          ++pos_;
          return JsonValue{std::move(arr)};
        }
        if (input_[pos_] != ',') return error("Expected ',' or ']' in JSON array");
        ++pos_;
      }
    }
    if (c == 't' && input_.substr(pos_, 4) == "true") {
      pos_ += 4;
      return JsonValue{true};
    }
    if (c == 'f' && input_.substr(pos_, 5) == "false") {
      pos_ += 5;
      return JsonValue{false};
    }
    if (c == 'n' && input_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return JsonValue{nullptr};
    }
    if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
      return parse_number();
    }
    return error("Unexpected character in JSON");
  }

  std::string_view input_;
  size_t pos_ = 0;
  size_t max_depth_;
};

}  // namespace

Result<JsonValue> parse_json(std::string_view input, size_t max_depth) {
  JsonParser parser(input, max_depth);
  return parser.parse();
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  out.push_back('"');
  return out;
}

}  // namespace aether
