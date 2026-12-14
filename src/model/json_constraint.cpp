#include "aether/model/constraint.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace aether {

namespace {

constexpr uint8_t kTypeObject = 1u << 0;
constexpr uint8_t kTypeArray = 1u << 1;
constexpr uint8_t kTypeString = 1u << 2;
constexpr uint8_t kTypeInteger = 1u << 3;
constexpr uint8_t kTypeNumber = 1u << 4;
constexpr uint8_t kTypeBoolean = 1u << 5;
constexpr uint8_t kTypeNull = 1u << 6;
constexpr uint8_t kTypeAny =
    kTypeObject | kTypeArray | kTypeString | kTypeInteger | kTypeNumber | kTypeBoolean | kTypeNull;

constexpr uint8_t kFlagSafeStr = 1u << 0;  // Non-empty, no '"', no '\\', no ASCII control < 0x20.
constexpr uint8_t kFlagWsOnly = 1u << 1;   // All ASCII whitespace (' ', '\t', '\n', '\r').

uint8_t parse_type_name(std::string_view t) {
  if (t == "object") return kTypeObject;
  if (t == "array") return kTypeArray;
  if (t == "string") return kTypeString;
  if (t == "integer") return kTypeInteger;
  if (t == "number") return kTypeNumber;
  if (t == "boolean") return kTypeBoolean;
  if (t == "null") return kTypeNull;
  return kTypeAny;
}

inline bool is_json_ws(uint8_t b) {
  return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline bool is_hex_digit(uint8_t b) {
  return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

struct SchemaNode {
  uint8_t type_mask = kTypeAny;
  std::vector<std::pair<std::string, int32_t>> properties;
  std::vector<std::string> required;
  bool additional_properties = true;
  int32_t items_schema = -1;  // -1 => any JSON value

  bool has_enum = false;
  std::vector<std::string> enum_strings;       // unescaped expected string values
  std::vector<std::string> enum_raw_literals;  // canonical literal tokens (42, true, false, null)

  std::vector<int32_t> alternatives;  // for anyOf / oneOf multi-schema branching

  int32_t find_property(std::string_view key, int32_t* out_idx = nullptr) const {
    for (size_t i = 0; i < properties.size(); ++i) {
      if (properties[i].first == key) {
        if (out_idx) *out_idx = static_cast<int32_t>(i);
        return properties[i].second;
      }
    }
    if (out_idx) *out_idx = -1;
    return -1;
  }

  int required_index(std::string_view key) const {
    for (size_t i = 0; i < required.size(); ++i) {
      if (required[i] == key) return static_cast<int>(i);
    }
    return -1;
  }
};

struct VocabTable {
  std::vector<std::string> token_bytes;
  std::vector<uint8_t> token_flags;
  std::vector<uint8_t> first_byte;
  std::array<std::vector<int32_t>, 256> by_first_byte;
};

uint64_t tokenizer_signature(const BpeTokenizer& tok) {
  uint64_t h = 14695981039346656037ull;
  auto mix = [&](uint64_t v) {
    h ^= v;
    h *= 1099511628211ull;
  };
  mix(tok.vocab_size());
  mix(static_cast<uint64_t>(static_cast<int64_t>(tok.unk_token_id())));
  const size_t n = tok.vocab_size();
  for (size_t step = 0; step < 32 && step < n; ++step) {
    const int32_t tid = static_cast<int32_t>((step * 9973) % n);
    int32_t arr[1] = {tid};
    auto d = tok.decode(arr, true);
    if (d) {
      for (unsigned char c : d.value()) mix(c);
    }
    mix(0xffu);
  }
  return h;
}

std::shared_ptr<const VocabTable> get_or_build_vocab_table(const BpeTokenizer& tok) {
  static std::mutex cache_mu;
  static std::unordered_map<uint64_t, std::shared_ptr<const VocabTable>> cache;

  const uint64_t sig = tokenizer_signature(tok);
  {
    std::lock_guard<std::mutex> lk(cache_mu);
    auto it = cache.find(sig);
    if (it != cache.end()) return it->second;
  }

  auto tbl = std::make_shared<VocabTable>();
  const size_t n = tok.vocab_size();
  tbl->token_bytes.resize(n);
  tbl->token_flags.assign(n, 0);
  tbl->first_byte.assign(n, 0);

  for (size_t i = 0; i < n; ++i) {
    int32_t arr[1] = {static_cast<int32_t>(i)};
    auto dec = tok.decode(arr, true);
    if (!dec || dec.value().empty()) continue;

    std::string s = std::move(dec.value());
    bool safe_str = true;
    bool ws_only = true;
    for (unsigned char ch : s) {
      if (!is_json_ws(ch)) ws_only = false;
      if (ch < 0x20u || ch == '"' || ch == '\\') safe_str = false;
    }
    uint8_t flags = 0;
    if (safe_str) flags |= kFlagSafeStr;
    if (ws_only) flags |= kFlagWsOnly;

    const uint8_t fb = static_cast<uint8_t>(s[0]);
    tbl->first_byte[i] = fb;
    tbl->token_flags[i] = flags;
    tbl->token_bytes[i] = std::move(s);
    tbl->by_first_byte[fb].push_back(static_cast<int32_t>(i));
  }

  std::lock_guard<std::mutex> lk(cache_mu);
  if (cache.size() >= 8) cache.clear();
  cache[sig] = tbl;
  return tbl;
}

std::string json_raw_literal_str(const JsonValue& v) {
  if (v.is_null()) return "null";
  if (v.is_bool()) return v.as_bool() ? "true" : "false";
  if (v.is_int()) return std::to_string(v.as_int());
  if (v.is_double()) {
    std::ostringstream oss;
    oss << v.as_double();
    return oss.str();
  }
  return "";
}

int32_t compile_schema_node(const JsonValue& schema, std::vector<SchemaNode>& out_nodes) {
  const int32_t id = static_cast<int32_t>(out_nodes.size());
  out_nodes.emplace_back();

  if (!schema.is_object()) {
    return id;
  }

  SchemaNode node;
  bool explicit_type = false;
  if (const auto* tv = schema.get("type")) {
    if (tv->is_string()) {
      node.type_mask = parse_type_name(tv->as_string());
      explicit_type = true;
    } else if (tv->is_array()) {
      node.type_mask = 0;
      for (const auto& item : tv->as_array()) {
        if (item.is_string()) node.type_mask |= parse_type_name(item.as_string());
      }
      if (node.type_mask == 0) node.type_mask = kTypeAny;
      explicit_type = true;
    }
  }

  if (const auto* cv = schema.get("const")) {
    node.has_enum = true;
    if (!explicit_type) node.type_mask = 0;
    if (cv->is_string()) {
      node.enum_strings.push_back(cv->as_string());
      if (!explicit_type) node.type_mask |= kTypeString;
    } else {
      const std::string lit = json_raw_literal_str(*cv);
      if (!lit.empty()) node.enum_raw_literals.push_back(lit);
      if (!explicit_type) {
        if (cv->is_bool()) node.type_mask |= kTypeBoolean;
        else if (cv->is_null()) node.type_mask |= kTypeNull;
        else if (cv->is_int()) node.type_mask |= kTypeInteger;
        else if (cv->is_number()) node.type_mask |= kTypeNumber;
      }
    }
  } else if (const auto* ev = schema.get("enum"); ev && ev->is_array() && !ev->as_array().empty()) {
    node.has_enum = true;
    if (!explicit_type) node.type_mask = 0;
    for (const auto& item : ev->as_array()) {
      if (item.is_string()) {
        node.enum_strings.push_back(item.as_string());
        if (!explicit_type) node.type_mask |= kTypeString;
      } else {
        const std::string lit = json_raw_literal_str(item);
        if (!lit.empty()) node.enum_raw_literals.push_back(lit);
        if (!explicit_type) {
          if (item.is_bool()) node.type_mask |= kTypeBoolean;
          else if (item.is_null()) node.type_mask |= kTypeNull;
          else if (item.is_int()) node.type_mask |= kTypeInteger;
          else if (item.is_number()) node.type_mask |= kTypeNumber;
        }
      }
    }
    if (node.type_mask == 0) node.type_mask = kTypeAny;
  }

  if (const auto* pv = schema.get("properties"); pv && pv->is_object()) {
    if (!explicit_type && !node.has_enum) node.type_mask = kTypeObject;
    for (const auto& [k, sub_v] : pv->as_object()) {
      const int32_t child_id = compile_schema_node(sub_v, out_nodes);
      node.properties.emplace_back(k, child_id);
    }
  }
  if (const auto* rv = schema.get("required"); rv && rv->is_array()) {
    for (const auto& r : rv->as_array()) {
      if (r.is_string()) node.required.push_back(r.as_string());
    }
  }
  if (const auto* ap = schema.get("additionalProperties"); ap && ap->is_bool()) {
    node.additional_properties = ap->as_bool();
  }
  if (const auto* iv = schema.get("items"); iv && iv->is_object()) {
    if (!explicit_type && !node.has_enum) node.type_mask = kTypeArray;
    node.items_schema = compile_schema_node(*iv, out_nodes);
  }

  const JsonValue* union_arr = schema.get("anyOf");
  if (!union_arr || !union_arr->is_array()) union_arr = schema.get("oneOf");
  if (union_arr && union_arr->is_array() && !union_arr->as_array().empty()) {
    for (const auto& alt : union_arr->as_array()) {
      const int32_t aid = compile_schema_node(alt, out_nodes);
      node.alternatives.push_back(aid);
    }
  }

  out_nodes[static_cast<size_t>(id)] = std::move(node);
  return id;
}

enum class Mode : uint8_t {
  ExpectValue,
  ExpectKeyOrEnd,
  ExpectColon,
  ExpectCommaOrEnd,
  ExpectElemOrEnd,
  InString,
  InEscape,
  InUnicodeHex,
  InNumber,
  InLiteral,
  Done,
};

struct Frame {
  bool is_object = true;
  int32_t schema_id = -1;
  uint64_t seen_required_mask = 0;
  uint64_t seen_props_mask = 0;
};

constexpr size_t kMaxDepth = 24;
constexpr size_t kInlineBufCap = 96;

// Fixed-size, trivially-copyable parser state -> zero heap allocation per token test!
struct ParserState {
  Mode mode = Mode::ExpectValue;
  uint8_t stack_depth = 0;
  std::array<Frame, kMaxDepth> stack{};
  int32_t active_schema = 0;  // index in schema_nodes, -1 => any

  bool string_is_key = false;
  bool track_str = false;
  bool obj_after_comma = false;
  uint8_t unicode_rem = 0;
  uint8_t ws_streak = 0;
  uint8_t buf_len = 0;
  int32_t pending_prop_schema = -1;
  std::array<char, kInlineBufCap> buf{};

  bool num_integer_only = false;
  bool num_neg = false;
  bool num_leading_zero = false;
  bool num_has_digit = false;
  bool num_has_dot = false;
  bool num_need_frac_digit = false;
  bool num_has_exp = false;
  bool num_need_exp_sign_or_digit = false;
  bool num_need_exp_digit = false;

  uint8_t lit_kind = 0;  // 0=none, 1=true, 2=false, 3=null
  uint8_t lit_pos = 0;

  std::string_view buf_view() const { return std::string_view(buf.data(), buf_len); }

  void push_buf(char c) {
    if (buf_len < kInlineBufCap) buf[buf_len++] = c;
  }
};

std::string_view lit_target_str(uint8_t kind) {
  switch (kind) {
    case 1: return "true";
    case 2: return "false";
    case 3: return "null";
    default: return "";
  }
}

bool has_all_required(const Frame& fr, const std::vector<SchemaNode>& nodes) {
  if (fr.schema_id < 0 || !fr.is_object) return true;
  const auto& req = nodes[static_cast<size_t>(fr.schema_id)].required;
  const size_t n = std::min<size_t>(req.size(), 64);
  for (size_t i = 0; i < n; ++i) {
    if ((fr.seen_required_mask & (1ull << i)) == 0) return false;
  }
  return true;
}

void mark_required_key(Frame& fr, const std::vector<SchemaNode>& nodes, std::string_view key) {
  if (fr.schema_id < 0) return;
  const auto& node = nodes[static_cast<size_t>(fr.schema_id)];
  const int ridx = node.required_index(key);
  if (ridx >= 0 && ridx < 64) {
    fr.seen_required_mask |= (1ull << ridx);
  }
  int32_t pidx = -1;
  node.find_property(key, &pidx);
  if (pidx >= 0 && pidx < 64) {
    fr.seen_props_mask |= (1ull << pidx);
  }
}

bool has_remaining_unseen_props(const Frame& fr, const std::vector<SchemaNode>& nodes) {
  if (fr.schema_id < 0 || !fr.is_object) return true;
  const auto& node = nodes[static_cast<size_t>(fr.schema_id)];
  if (node.additional_properties) return true;
  const size_t n = std::min<size_t>(node.properties.size(), 64);
  for (size_t i = 0; i < n; ++i) {
    if ((fr.seen_props_mask & (1ull << i)) == 0) return true;
  }
  return false;
}

bool complete_value(ParserState& st) {
  if (st.stack_depth == 0) {
    st.mode = Mode::Done;
  } else {
    st.mode = Mode::ExpectCommaOrEnd;
  }
  return true;
}

bool check_prefix_against_enum_or_keys(const ParserState& st,
                                       const std::vector<SchemaNode>& nodes,
                                       std::string_view candidate, bool exact) {
  if (st.string_is_key) {
    if (st.stack_depth == 0) return true;
    const Frame& fr = st.stack[st.stack_depth - 1];
    if (fr.schema_id < 0) return true;
    const SchemaNode& obj_node = nodes[static_cast<size_t>(fr.schema_id)];
    if (obj_node.additional_properties) return true;
    for (size_t i = 0; i < obj_node.properties.size(); ++i) {
      if (i < 64 && (fr.seen_props_mask & (1ull << i)) != 0) continue;
      const auto& k = obj_node.properties[i].first;
      if (exact ? (k == candidate) : k.starts_with(candidate)) return true;
    }
    return false;
  }
  if (st.active_schema < 0) return true;
  const SchemaNode& n = nodes[static_cast<size_t>(st.active_schema)];
  if (!n.has_enum) return true;
  for (const auto& es : n.enum_strings) {
    if (exact ? (es == candidate) : es.starts_with(candidate)) return true;
  }
  return false;
}

bool is_unrestricted_in_string(const ParserState& st, const std::vector<SchemaNode>& nodes) {
  if (st.mode != Mode::InString) return false;
  if (st.string_is_key) {
    if (st.stack_depth == 0 || st.stack[st.stack_depth - 1].schema_id < 0) return true;
    return nodes[static_cast<size_t>(st.stack[st.stack_depth - 1].schema_id)].additional_properties;
  }
  if (st.active_schema < 0) return true;
  return !nodes[static_cast<size_t>(st.active_schema)].has_enum;
}

bool step_byte_single(ParserState& st, uint8_t b, const std::vector<SchemaNode>& nodes);

bool finish_number_and_step(ParserState& st, uint8_t b, const std::vector<SchemaNode>& nodes) {
  if (!st.num_has_digit || st.num_need_frac_digit || st.num_need_exp_digit ||
      st.num_need_exp_sign_or_digit) {
    return false;
  }
  if (st.active_schema >= 0) {
    const SchemaNode& n = nodes[static_cast<size_t>(st.active_schema)];
    if (n.has_enum && !n.enum_raw_literals.empty()) {
      const std::string_view nb = st.buf_view();
      bool found = false;
      for (const auto& lit : n.enum_raw_literals) {
        if (lit == nb) {
          found = true;
          break;
        }
      }
      if (!found) return false;
    }
  }
  st.buf_len = 0;
  complete_value(st);
  return step_byte_single(st, b, nodes);
}

bool handle_structural_ws(ParserState& st, bool allow_at_all) {
  if (!allow_at_all) return false;
  // Cap consecutive structural whitespace to 2 bytes to prevent greedy whitespace loops.
  if (st.ws_streak >= 2) return false;
  ++st.ws_streak;
  return true;
}

bool step_byte_single(ParserState& st, uint8_t b, const std::vector<SchemaNode>& nodes) {
  if (st.mode == Mode::Done) {
    return is_json_ws(b) && st.ws_streak < 1 && (++st.ws_streak, true);
  }
  if (st.mode == Mode::InString) {
    st.ws_streak = 0;
    if (b < 0x20u) return false;
    if (b == '"') {
      if (st.track_str && !check_prefix_against_enum_or_keys(st, nodes, st.buf_view(), true)) {
        return false;
      }
      if (st.string_is_key) {
        int32_t prop_schema = -1;
        if (st.stack_depth > 0) {
          Frame& fr = st.stack[st.stack_depth - 1];
          if (fr.schema_id >= 0) {
            prop_schema = nodes[static_cast<size_t>(fr.schema_id)].find_property(st.buf_view());
            mark_required_key(fr, nodes, st.buf_view());
          }
        }
        st.pending_prop_schema = prop_schema;
        st.buf_len = 0;
        st.mode = Mode::ExpectColon;
        return true;
      }
      st.buf_len = 0;
      return complete_value(st);
    }
    if (b == '\\') {
      bool strict_str = st.track_str;
      if (st.string_is_key && st.stack_depth > 0 && st.stack[st.stack_depth - 1].schema_id >= 0) {
        strict_str = !nodes[static_cast<size_t>(st.stack[st.stack_depth - 1].schema_id)].additional_properties;
      }
      if (strict_str) return false;
      st.mode = Mode::InEscape;
      return true;
    }
    if (st.track_str) {
      st.push_buf(static_cast<char>(b));
      return check_prefix_against_enum_or_keys(st, nodes, st.buf_view(), false);
    }
    return true;
  }

  switch (st.mode) {
    case Mode::ExpectValue: {
      if (is_json_ws(b)) {
        // Disallow leading whitespace at root depth 0 so JSON opens immediately.
        return handle_structural_ws(st, st.stack_depth > 0);
      }
      st.ws_streak = 0;
      const SchemaNode* node =
          (st.active_schema >= 0) ? &nodes[static_cast<size_t>(st.active_schema)] : nullptr;
      const uint8_t mask = node ? node->type_mask : kTypeAny;

      if (b == '{' && (mask & kTypeObject)) {
        if (st.stack_depth >= kMaxDepth) return false;
        st.stack[st.stack_depth++] = Frame{true, st.active_schema, 0};
        st.mode = Mode::ExpectKeyOrEnd;
        st.obj_after_comma = false;
        return true;
      }
      if (b == '[' && (mask & kTypeArray)) {
        if (st.stack_depth >= kMaxDepth) return false;
        st.stack[st.stack_depth++] = Frame{false, st.active_schema, 0};
        st.active_schema = node ? node->items_schema : -1;
        st.mode = Mode::ExpectElemOrEnd;
        return true;
      }
      if (b == '"' && (mask & kTypeString)) {
        if (node && node->has_enum && node->enum_strings.empty()) return false;
        st.mode = Mode::InString;
        st.string_is_key = false;
        st.track_str = (node != nullptr && node->has_enum);
        st.buf_len = 0;
        return true;
      }
      if ((b == '-' || (b >= '0' && b <= '9')) && (mask & (kTypeNumber | kTypeInteger))) {
        const bool int_only = ((mask & kTypeNumber) == 0);
        if (node && node->has_enum && !node->enum_raw_literals.empty()) {
          const char ch = static_cast<char>(b);
          bool prefix_ok = false;
          for (const auto& lit : node->enum_raw_literals) {
            if (!lit.empty() && lit[0] == ch) {
              prefix_ok = true;
              break;
            }
          }
          if (!prefix_ok) return false;
        }
        st.mode = Mode::InNumber;
        st.num_integer_only = int_only;
        st.num_neg = (b == '-');
        st.num_leading_zero = (b == '0');
        st.num_has_digit = (b >= '0' && b <= '9');
        st.num_has_dot = false;
        st.num_need_frac_digit = false;
        st.num_has_exp = false;
        st.num_need_exp_sign_or_digit = false;
        st.num_need_exp_digit = false;
        st.buf_len = 0;
        st.push_buf(static_cast<char>(b));
        return true;
      }
      if (b == 't' && (mask & kTypeBoolean)) {
        if (node && node->has_enum) {
          bool ok = false;
          for (const auto& l : node->enum_raw_literals) ok = ok || (l == "true");
          if (!ok) return false;
        }
        st.mode = Mode::InLiteral;
        st.lit_kind = 1;
        st.lit_pos = 1;
        return true;
      }
      if (b == 'f' && (mask & kTypeBoolean)) {
        if (node && node->has_enum) {
          bool ok = false;
          for (const auto& l : node->enum_raw_literals) ok = ok || (l == "false");
          if (!ok) return false;
        }
        st.mode = Mode::InLiteral;
        st.lit_kind = 2;
        st.lit_pos = 1;
        return true;
      }
      if (b == 'n' && (mask & kTypeNull)) {
        if (node && node->has_enum) {
          bool ok = false;
          for (const auto& l : node->enum_raw_literals) ok = ok || (l == "null");
          if (!ok) return false;
        }
        st.mode = Mode::InLiteral;
        st.lit_kind = 3;
        st.lit_pos = 1;
        return true;
      }
      return false;
    }

    case Mode::ExpectKeyOrEnd: {
      if (is_json_ws(b)) return handle_structural_ws(st, true);
      st.ws_streak = 0;
      if (b == '}') {
        if (st.obj_after_comma) return false;
        if (st.stack_depth == 0 || !st.stack[st.stack_depth - 1].is_object) return false;
        if (!has_all_required(st.stack[st.stack_depth - 1], nodes)) return false;
        --st.stack_depth;
        return complete_value(st);
      }
      if (b == '"') {
        st.mode = Mode::InString;
        st.string_is_key = true;
        st.obj_after_comma = false;
        const Frame& fr = st.stack[st.stack_depth - 1];
        st.track_str = (fr.schema_id >= 0);
        st.buf_len = 0;
        return true;
      }
      return false;
    }

    case Mode::ExpectColon: {
      if (is_json_ws(b)) return handle_structural_ws(st, true);
      st.ws_streak = 0;
      if (b == ':') {
        if (st.stack_depth == 0 || !st.stack[st.stack_depth - 1].is_object) return false;
        st.active_schema = st.pending_prop_schema;
        st.mode = Mode::ExpectValue;
        return true;
      }
      return false;
    }

    case Mode::ExpectCommaOrEnd: {
      if (is_json_ws(b)) return handle_structural_ws(st, true);
      st.ws_streak = 0;
      if (st.stack_depth == 0) return false;
      const Frame& top = st.stack[st.stack_depth - 1];
      if (top.is_object) {
        if (b == ',') {
          if (!has_remaining_unseen_props(top, nodes)) return false;
          st.mode = Mode::ExpectKeyOrEnd;
          st.obj_after_comma = true;
          return true;
        }
        if (b == '}') {
          if (!has_all_required(top, nodes)) return false;
          --st.stack_depth;
          return complete_value(st);
        }
        return false;
      } else {
        if (b == ',') {
          st.active_schema =
              (top.schema_id >= 0) ? nodes[static_cast<size_t>(top.schema_id)].items_schema : -1;
          st.mode = Mode::ExpectValue;
          return true;
        }
        if (b == ']') {
          --st.stack_depth;
          return complete_value(st);
        }
        return false;
      }
    }

    case Mode::ExpectElemOrEnd: {
      if (is_json_ws(b)) return handle_structural_ws(st, true);
      st.ws_streak = 0;
      if (b == ']') {
        if (st.stack_depth == 0 || st.stack[st.stack_depth - 1].is_object) return false;
        --st.stack_depth;
        return complete_value(st);
      }
      st.mode = Mode::ExpectValue;
      return step_byte_single(st, b, nodes);
    }

    case Mode::InEscape: {
      if (b == 'u') {
        st.mode = Mode::InUnicodeHex;
        st.unicode_rem = 4;
        return true;
      }
      char decoded = 0;
      switch (b) {
        case '"': decoded = '"'; break;
        case '\\': decoded = '\\'; break;
        case '/': decoded = '/'; break;
        case 'b': decoded = '\b'; break;
        case 'f': decoded = '\f'; break;
        case 'n': decoded = '\n'; break;
        case 'r': decoded = '\r'; break;
        case 't': decoded = '\t'; break;
        default: return false;
      }
      st.mode = Mode::InString;
      if (st.track_str) {
        st.push_buf(decoded);
        return check_prefix_against_enum_or_keys(st, nodes, st.buf_view(), false);
      }
      return true;
    }

    case Mode::InUnicodeHex: {
      if (!is_hex_digit(b)) return false;
      --st.unicode_rem;
      if (st.unicode_rem == 0) {
        if (st.track_str) st.push_buf('?');
        st.mode = Mode::InString;
      }
      return true;
    }

    case Mode::InNumber: {
      if (st.num_need_exp_sign_or_digit) {
        st.num_need_exp_sign_or_digit = false;
        if (b == '+' || b == '-') {
          st.push_buf(static_cast<char>(b));
          st.num_need_exp_digit = true;
          return true;
        }
        if (b >= '0' && b <= '9') {
          st.push_buf(static_cast<char>(b));
          st.num_need_exp_digit = false;
          return true;
        }
        return false;
      }
      if (st.num_need_exp_digit) {
        if (b >= '0' && b <= '9') {
          st.push_buf(static_cast<char>(b));
          st.num_need_exp_digit = false;
          return true;
        }
        return false;
      }
      if (!st.num_has_digit) {
        if (b >= '0' && b <= '9') {
          st.push_buf(static_cast<char>(b));
          st.num_has_digit = true;
          st.num_leading_zero = (b == '0');
          return true;
        }
        return false;
      }
      if (b >= '0' && b <= '9') {
        if (st.num_leading_zero && !st.num_has_dot && !st.num_has_exp) return false;
        st.push_buf(static_cast<char>(b));
        st.num_need_frac_digit = false;
        return true;
      }
      if (b == '.' && !st.num_integer_only && !st.num_has_dot && !st.num_has_exp) {
        st.push_buf('.');
        st.num_has_dot = true;
        st.num_need_frac_digit = true;
        st.num_leading_zero = false;
        return true;
      }
      if ((b == 'e' || b == 'E') && !st.num_integer_only && !st.num_has_exp && !st.num_need_frac_digit) {
        st.push_buf(static_cast<char>(b));
        st.num_has_exp = true;
        st.num_need_exp_sign_or_digit = true;
        st.num_leading_zero = false;
        return true;
      }
      return finish_number_and_step(st, b, nodes);
    }

    case Mode::InLiteral: {
      const std::string_view tgt = lit_target_str(st.lit_kind);
      if (st.lit_pos < tgt.size() && b == static_cast<uint8_t>(tgt[st.lit_pos])) {
        ++st.lit_pos;
        if (st.lit_pos == tgt.size()) {
          return complete_value(st);
        }
        return true;
      }
      return false;
    }

    default:
      return false;
  }
}

void expand_alternatives(std::vector<ParserState>& states, const std::vector<SchemaNode>& nodes) {
  std::vector<ParserState> out;
  out.reserve(states.size());
  for (const auto& s : states) {
    if (s.mode == Mode::ExpectValue && s.active_schema >= 0 &&
        !nodes[static_cast<size_t>(s.active_schema)].alternatives.empty()) {
      const auto& alts = nodes[static_cast<size_t>(s.active_schema)].alternatives;
      for (int32_t aid : alts) {
        ParserState copy = s;
        copy.active_schema = aid;
        out.push_back(copy);
        if (out.size() >= 8) break;
      }
    } else {
      out.push_back(s);
    }
    if (out.size() >= 8) break;
  }
  states = std::move(out);
}

bool step_bytes_branch(const ParserState& st_in, std::string_view bytes,
                       const std::vector<SchemaNode>& nodes, ParserState& st_out) {
  ParserState cur = st_in;
  for (size_t idx = 0; idx < bytes.size(); ++idx) {
    const uint8_t ch = static_cast<uint8_t>(bytes[idx]);
    if (cur.mode == Mode::ExpectValue && cur.active_schema >= 0 &&
        !nodes[static_cast<size_t>(cur.active_schema)].alternatives.empty() &&
        !is_json_ws(ch)) {
      const auto& alts = nodes[static_cast<size_t>(cur.active_schema)].alternatives;
      for (int32_t aid : alts) {
        ParserState br = cur;
        br.active_schema = aid;
        if (step_byte_single(br, ch, nodes) &&
            step_bytes_branch(br, bytes.substr(idx + 1), nodes, st_out)) {
          return true;
        }
      }
      return false;
    }
    if (!step_byte_single(cur, ch, nodes)) return false;
  }
  st_out = cur;
  return true;
}

bool branch_is_complete(const ParserState& st, const std::vector<SchemaNode>& nodes) {
  if (st.mode == Mode::Done && st.stack_depth == 0) return true;
  if (st.mode == Mode::InNumber && st.stack_depth == 0 && st.num_has_digit &&
      !st.num_need_frac_digit && !st.num_need_exp_digit && !st.num_need_exp_sign_or_digit) {
    if (st.active_schema >= 0) {
      const SchemaNode& n = nodes[static_cast<size_t>(st.active_schema)];
      if (n.has_enum && !n.enum_raw_literals.empty()) {
        const std::string_view nb = st.buf_view();
        for (const auto& lit : n.enum_raw_literals) {
          if (lit == nb) return true;
        }
        return false;
      }
    }
    return true;
  }
  return false;
}

}  // namespace

struct JsonConstraint::Impl {
  std::shared_ptr<const VocabTable> vocab;
  std::vector<SchemaNode> schema_nodes;
  std::vector<ParserState> branches;

  bool is_complete() const {
    for (const auto& br : branches) {
      if (branch_is_complete(br, schema_nodes)) return true;
    }
    return false;
  }

  bool is_closed() const {
    for (const auto& br : branches) {
      if (br.mode == Mode::Done && br.stack_depth == 0) return true;
    }
    return false;
  }

  bool accepts_bytes(std::string_view bytes) const {
    if (bytes.empty()) return false;
    ParserState dummy;
    for (const auto& br : branches) {
      if (step_bytes_branch(br, bytes, schema_nodes, dummy)) return true;
    }
    return false;
  }

  Status accept_bytes(std::string_view bytes) {
    std::vector<ParserState> next;
    for (const auto& br : branches) {
      if (br.mode == Mode::ExpectValue && br.active_schema >= 0 &&
          !schema_nodes[static_cast<size_t>(br.active_schema)].alternatives.empty()) {
        std::vector<ParserState> expanded{br};
        expand_alternatives(expanded, schema_nodes);
        for (const auto& eb : expanded) {
          ParserState out;
          if (step_bytes_branch(eb, bytes, schema_nodes, out)) {
            next.push_back(out);
            if (next.size() >= 8) break;
          }
        }
      } else {
        ParserState out;
        if (step_bytes_branch(br, bytes, schema_nodes, out)) {
          next.push_back(out);
        }
      }
      if (next.size() >= 8) break;
    }
    if (next.empty()) {
      return Status::err(ErrorCode::InvalidArgument, "JSON constraint rejected generated token");
    }
    branches = std::move(next);
    return Status::ok();
  }
};

JsonConstraint::JsonConstraint(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
JsonConstraint::~JsonConstraint() = default;

Result<std::unique_ptr<JsonConstraint>> JsonConstraint::from_json_object(const BpeTokenizer& tok) {
  auto impl = std::make_unique<Impl>();
  impl->vocab = get_or_build_vocab_table(tok);
  SchemaNode root;
  root.type_mask = kTypeObject;
  impl->schema_nodes.push_back(std::move(root));
  ParserState st;
  st.mode = Mode::ExpectValue;
  st.active_schema = 0;
  impl->branches.push_back(st);
  return std::unique_ptr<JsonConstraint>(new JsonConstraint(std::move(impl)));
}

Result<std::unique_ptr<JsonConstraint>> JsonConstraint::from_json_schema(const BpeTokenizer& tok,
                                                                         const JsonValue& schema) {
  auto impl = std::make_unique<Impl>();
  impl->vocab = get_or_build_vocab_table(tok);
  compile_schema_node(schema, impl->schema_nodes);
  ParserState st;
  st.mode = Mode::ExpectValue;
  st.active_schema = 0;
  impl->branches.push_back(st);
  expand_alternatives(impl->branches, impl->schema_nodes);
  return std::unique_ptr<JsonConstraint>(new JsonConstraint(std::move(impl)));
}

bool JsonConstraint::is_complete() const { return impl_->is_complete(); }
bool JsonConstraint::is_closed() const { return impl_->is_closed(); }
bool JsonConstraint::accepts_bytes(std::string_view bytes) const { return impl_->accepts_bytes(bytes); }
Status JsonConstraint::accept_bytes(std::string_view bytes) { return impl_->accept_bytes(bytes); }

Status JsonConstraint::accept_token(int32_t token_id) {
  if (token_id < 0 || static_cast<size_t>(token_id) >= impl_->vocab->token_bytes.size()) {
    return Status::ok();
  }
  const std::string& bytes = impl_->vocab->token_bytes[static_cast<size_t>(token_id)];
  if (bytes.empty()) {
    return Status::ok();
  }
  return impl_->accept_bytes(bytes);
}

void JsonConstraint::mask_logits(std::span<float> logits, std::span<const int32_t> eos_ids) const {
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const size_t n_logits = logits.size();
  const auto& vocab = *impl_->vocab;
  const size_t n_vocab = std::min(n_logits, vocab.token_bytes.size());

  const bool complete = impl_->is_complete();
  std::vector<std::pair<int32_t, float>> saved_eos;
  if (complete) {
    saved_eos.reserve(eos_ids.size());
    for (int32_t eid : eos_ids) {
      if (eid >= 0 && static_cast<size_t>(eid) < n_logits && std::isfinite(logits[static_cast<size_t>(eid)])) {
        saved_eos.emplace_back(eid, logits[static_cast<size_t>(eid)]);
      }
    }
  }

  int32_t fallback_tok = -1;
  float fallback_val = neg_inf;
  bool all_unrestricted_str = !impl_->branches.empty();
  for (const auto& br : impl_->branches) {
    if (!is_unrestricted_in_string(br, impl_->schema_nodes)) {
      all_unrestricted_str = false;
      break;
    }
  }

  size_t allowed_count = saved_eos.size();
  if (all_unrestricted_str) {
    for (size_t i = 0; i < n_vocab; ++i) {
      const float v = logits[i];
      if (std::isfinite(v) && v > fallback_val) {
        fallback_val = v;
        fallback_tok = static_cast<int32_t>(i);
      }
      if (vocab.token_flags[i] & kFlagSafeStr) {
        if (std::isfinite(v)) ++allowed_count;
      } else if (!vocab.token_bytes[i].empty() && impl_->accepts_bytes(vocab.token_bytes[i])) {
        if (std::isfinite(v)) ++allowed_count;
      } else {
        logits[i] = neg_inf;
      }
    }
    for (size_t i = n_vocab; i < n_logits; ++i) logits[i] = neg_inf;
  } else {
    std::array<bool, 256> byte_ok{};
    for (int b = 0; b < 256; ++b) {
      const char ch = static_cast<char>(b);
      if (impl_->accepts_bytes(std::string_view(&ch, 1))) {
        byte_ok[static_cast<size_t>(b)] = true;
      }
    }
    for (size_t i = 0; i < n_vocab; ++i) {
      const float v = logits[i];
      if (std::isfinite(v) && v > fallback_val) {
        fallback_val = v;
        fallback_tok = static_cast<int32_t>(i);
      }
      if (vocab.token_bytes[i].empty() || !byte_ok[vocab.first_byte[i]]) {
        logits[i] = neg_inf;
      }
    }
    for (size_t i = n_vocab; i < n_logits; ++i) logits[i] = neg_inf;

    for (int b = 0; b < 256; ++b) {
      if (!byte_ok[static_cast<size_t>(b)]) continue;
      for (int32_t tid : vocab.by_first_byte[static_cast<size_t>(b)]) {
        if (static_cast<size_t>(tid) >= n_vocab) continue;
        const std::string& tb = vocab.token_bytes[static_cast<size_t>(tid)];
        if (tb.size() == 1 || impl_->accepts_bytes(tb)) {
          if (std::isfinite(logits[static_cast<size_t>(tid)])) ++allowed_count;
        } else {
          logits[static_cast<size_t>(tid)] = neg_inf;
        }
      }
    }
  }

  for (const auto& [eid, val] : saved_eos) {
    logits[static_cast<size_t>(eid)] = val;
  }

  if (allowed_count == 0 && fallback_tok >= 0) {
    logits[static_cast<size_t>(fallback_tok)] = fallback_val;
  }
}

}  // namespace aether
