#include "aether/tokenizer/bpe_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>

#include "aether/format/json.hpp"

namespace aether {

namespace {

void append_utf8_cp(std::string& out, uint32_t cp) {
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

uint32_t next_utf8_cp(std::string_view s, size_t& i) {
  const uint8_t b0 = static_cast<uint8_t>(s[i]);
  if (b0 < 0x80u) {
    ++i;
    return b0;
  }
  if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
    const uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu);
    i += 2;
    return cp;
  }
  if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
    const uint32_t cp = ((b0 & 0x0Fu) << 12) |
                        ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) |
                        (static_cast<uint8_t>(s[i + 2]) & 0x3Fu);
    i += 3;
    return cp;
  }
  if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
    const uint32_t cp = ((b0 & 0x07u) << 18) |
                        ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                        ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) |
                        (static_cast<uint8_t>(s[i + 3]) & 0x3Fu);
    i += 4;
    return cp;
  }
  ++i;
  return b0;
}

bool is_ascii_letter(uint32_t cp) {
  return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
}

bool is_letter_cp(uint32_t cp) {
  if (cp < 128) return is_ascii_letter(cp);
  // Treat non-ASCII multibyte non-whitespace symbols reasonably as word characters for pre-tokenization.
  return cp >= 0xC0u;
}

bool is_digit_cp(uint32_t cp) {
  return cp >= '0' && cp <= '9';
}

bool is_space_cp(uint32_t cp) {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v';
}

std::vector<std::string_view> pretokenize_segment(std::string_view text) {
  std::vector<std::string_view> chunks;
  size_t pos = 0;
  while (pos < text.size()) {
    // 1. Contractions: 's 't 're 've 'm 'll 'd (case-insensitive)
    if (text[pos] == '\'' && pos + 1 < text.size()) {
      auto lower = [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); };
      const char c1 = lower(text[pos + 1]);
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        chunks.push_back(text.substr(pos, 2));
        pos += 2;
        continue;
      }
      if (pos + 2 < text.size()) {
        const char c2 = lower(text[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          chunks.push_back(text.substr(pos, 3));
          pos += 3;
          continue;
        }
      }
    }

    size_t peek = pos;
    const uint32_t cp0 = next_utf8_cp(text, peek);

    // 2. Single digit
    if (is_digit_cp(cp0)) {
      chunks.push_back(text.substr(pos, peek - pos));
      pos = peek;
      continue;
    }

    // 3. Optional single non-(CR/LF/letter/digit) prefix followed by letters
    if (is_letter_cp(cp0)) {
      size_t end = peek;
      while (end < text.size()) {
        size_t next_p = end;
        const uint32_t cp = next_utf8_cp(text, next_p);
        if (!is_letter_cp(cp)) break;
        end = next_p;
      }
      chunks.push_back(text.substr(pos, end - pos));
      pos = end;
      continue;
    }

    if (cp0 != '\r' && cp0 != '\n' && !is_digit_cp(cp0) && peek < text.size()) {
      size_t peek2 = peek;
      const uint32_t cp1 = next_utf8_cp(text, peek2);
      if (is_letter_cp(cp1)) {
        size_t end = peek2;
        while (end < text.size()) {
          size_t next_p = end;
          const uint32_t cp = next_utf8_cp(text, next_p);
          if (!is_letter_cp(cp)) break;
          end = next_p;
        }
        chunks.push_back(text.substr(pos, end - pos));
        pos = end;
        continue;
      }
    }

    // 4. Optional single space + punctuation run + optional newlines
    auto is_punct = [](uint32_t cp) {
      return !is_space_cp(cp) && !is_letter_cp(cp) && !is_digit_cp(cp);
    };
    if (is_punct(cp0) || (cp0 == ' ' && peek < text.size())) {
      size_t scan = (cp0 == ' ') ? peek : pos;
      size_t scan_next = scan;
      if (scan < text.size() && is_punct(next_utf8_cp(text, scan_next))) {
        size_t end = scan_next;
        while (end < text.size()) {
          size_t next_p = end;
          const uint32_t cp = next_utf8_cp(text, next_p);
          if (!is_punct(cp)) break;
          end = next_p;
        }
        while (end < text.size() && (text[end] == '\r' || text[end] == '\n')) ++end;
        chunks.push_back(text.substr(pos, end - pos));
        pos = end;
        continue;
      }
    }

    // 5. Whitespace runs
    if (is_space_cp(cp0)) {
      size_t end = peek;
      while (end < text.size() && is_space_cp(static_cast<unsigned char>(text[end]))) {
        // Keep a trailing space detached when followed by a non-space chunk so " word" attaches cleanly.
        if (text[end] == ' ' && end + 1 < text.size() &&
            !is_space_cp(static_cast<unsigned char>(text[end + 1]))) {
          break;
        }
        ++end;
      }
      chunks.push_back(text.substr(pos, end - pos));
      pos = end;
      continue;
    }

    chunks.push_back(text.substr(pos, peek - pos));
    pos = peek;
  }
  return chunks;
}

}  // namespace

void BpeTokenizer::init_byte_tables() {
  bool direct[256]{};
  for (int b = 33; b <= 126; ++b) direct[b] = true;
  for (int b = 161; b <= 172; ++b) direct[b] = true;
  for (int b = 174; b <= 255; ++b) direct[b] = true;

  uint32_t extra = 256;
  for (int b = 0; b < 256; ++b) {
    const uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
    std::string utf8;
    append_utf8_cp(utf8, cp);
    byte_to_utf8_[b] = std::move(utf8);
    codepoint_to_byte_.emplace(cp, static_cast<uint8_t>(b));
  }
}

Result<BpeTokenizer> BpeTokenizer::load_from_json_str(std::string_view json_text) {
  auto parsed = parse_json(json_text);
  if (!parsed) return parsed.status();
  if (!parsed.value().is_object()) {
    return Status::err(ErrorCode::ParseError, "tokenizer.json root must be an object");
  }

  const JsonValue& root = parsed.value();
  const JsonValue* model = root.get("model");
  if (!model || !model->is_object()) {
    return Status::err(ErrorCode::ParseError, "tokenizer.json missing 'model' object");
  }
  const JsonValue* vocab_v = model->get("vocab");
  if (!vocab_v || !vocab_v->is_object()) {
    return Status::err(ErrorCode::ParseError, "tokenizer.json missing 'model.vocab'");
  }

  BpeTokenizer tok;
  tok.init_byte_tables();

  for (const auto& [token_str, id_val] : vocab_v->as_object()) {
    if (!id_val.is_int()) continue;
    const int32_t id = static_cast<int32_t>(id_val.as_int());
    tok.vocab_.emplace(token_str, id);
    tok.id_to_token_.emplace(id, token_str);
  }

  if (const JsonValue* unk = model->get("unk_token"); unk && unk->is_string()) {
    const auto it = tok.vocab_.find(unk->as_string());
    if (it != tok.vocab_.end()) tok.unk_id_ = it->second;
  }

  if (const JsonValue* merges_v = model->get("merges"); merges_v && merges_v->is_array()) {
    int32_t rank = 0;
    for (const auto& entry : merges_v->as_array()) {
      std::string key;
      if (entry.is_string()) {
        const std::string& s = entry.as_string();
        const size_t sp = s.find(' ');
        if (sp == std::string::npos) continue;
        key = s.substr(0, sp) + '\x01' + s.substr(sp + 1);
      } else if (entry.is_array() && entry.as_array().size() == 2 &&
                 entry.as_array()[0].is_string() && entry.as_array()[1].is_string()) {
        key = entry.as_array()[0].as_string() + '\x01' + entry.as_array()[1].as_string();
      } else {
        continue;
      }
      tok.merge_ranks_.emplace(std::move(key), rank++);
    }
  }

  if (const JsonValue* added_v = root.get("added_tokens"); added_v && added_v->is_array()) {
    for (const auto& item : added_v->as_array()) {
      if (!item.is_object()) continue;
      const JsonValue* content = item.get("content");
      const JsonValue* id_v = item.get("id");
      const JsonValue* special_v = item.get("special");
      if (!content || !content->is_string() || !id_v || !id_v->is_int()) continue;
      AddedToken at;
      at.content = content->as_string();
      at.id = static_cast<int32_t>(id_v->as_int());
      at.special = special_v && special_v->is_bool() ? special_v->as_bool() : false;
      tok.vocab_.insert_or_assign(at.content, at.id);
      tok.id_to_token_.insert_or_assign(at.id, at.content);
      if (at.special) tok.special_ids_.emplace(at.id, true);
      if (!at.content.empty()) tok.added_tokens_.push_back(std::move(at));
    }
    std::sort(tok.added_tokens_.begin(), tok.added_tokens_.end(),
              [](const AddedToken& a, const AddedToken& b) {
                return a.content.size() > b.content.size();
              });
  }

  return tok;
}

Result<BpeTokenizer> BpeTokenizer::load_from_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status::err(ErrorCode::IoError, "Failed to open tokenizer.json: " + path.string());
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return load_from_json_str(ss.str());
}

void BpeTokenizer::DenseStrings::build(const std::vector<std::string>& values, bool merges) {
  size_t total = 0;
  for (const auto& value : values) {
    if (!merges || value.find(' ') != std::string::npos) total += value.size();
  }
  bytes.reserve(total);
  ends.reserve(values.size());
  for (const auto& value : values) {
    if (merges) {
      const auto split = value.find(' ');
      if (split == std::string::npos) continue;
      const auto base = bytes.size();
      bytes.append(value);
      bytes[base + split] = '\x01';
    } else {
      bytes.append(value);
    }
    ends.push_back(bytes.size());
  }
  sorted.resize(ends.size());
  std::iota(sorted.begin(), sorted.end(), 0);
  // Preserve first-insertion wins for duplicate tokens and merge pairs.
  std::sort(sorted.begin(), sorted.end(), [this](int32_t a, int32_t b) {
    const int cmp = at(a).compare(at(b));
    return cmp < 0 || (cmp == 0 && a < b);
  });
}

std::string_view BpeTokenizer::DenseStrings::at(int32_t id) const {
  if (id < 0 || static_cast<size_t>(id) >= ends.size()) return {};
  const size_t start = id ? ends[id - 1] : 0;
  return std::string_view(bytes).substr(start, ends[id] - start);
}

std::optional<int32_t> BpeTokenizer::DenseStrings::find(std::string_view key) const {
  const auto it = std::lower_bound(sorted.begin(), sorted.end(), key,
      [this](int32_t id, std::string_view value) { return at(id) < value; });
  if (it == sorted.end() || at(*it) != key) return std::nullopt;
  return *it;
}

std::optional<int32_t> BpeTokenizer::lookup_token(std::string_view token) const {
  if (!pieces_.ends.empty()) return pieces_.find(token);
  const auto it = vocab_.find(std::string(token));
  if (it == vocab_.end()) return std::nullopt;
  return it->second;
}

Result<BpeTokenizer> BpeTokenizer::load_from_gguf(const GgufFile& gguf) {
  const auto* tokens_res = gguf.find_meta("tokenizer.ggml.tokens");
  if (!tokens_res || tokens_res->str_array.empty()) {
    return Status::err(ErrorCode::ParseError, "GGUF missing tokenizer.ggml.tokens array");
  }
  const auto& tokens = tokens_res->str_array;
  const auto* types_res = gguf.find_meta("tokenizer.ggml.token_type");

  BpeTokenizer tok;
  tok.init_byte_tables();
  if (tokens.size() > std::numeric_limits<int32_t>::max())
    return Status::err(ErrorCode::BoundsError, "Too many GGUF tokenizer entries");
  tok.pieces_.build(tokens, false);

  for (size_t i = 0; i < tokens.size(); ++i) {
    const int32_t id = static_cast<int32_t>(i);
    const std::string& piece = tokens[i];
    int64_t ttype = 1;
    if (types_res && i < types_res->int_array.size()) ttype = types_res->int_array[i];
    if (ttype == 3 || ttype == 4) {
      AddedToken at;
      at.content = piece;
      at.id = id;
      at.special = (ttype == 3);
      if (at.special) tok.special_ids_.emplace(id, true);
      if (!at.content.empty()) tok.added_tokens_.push_back(std::move(at));
    }
  }
  std::sort(tok.added_tokens_.begin(), tok.added_tokens_.end(),
            [](const AddedToken& a, const AddedToken& b) {
              return a.content.size() > b.content.size();
            });

  if (auto unk_r = gguf.get_int("tokenizer.ggml.unknown_token_id"); unk_r) {
    tok.unk_id_ = static_cast<int32_t>(unk_r.value());
  }
  if (const auto* merges_res = gguf.find_meta("tokenizer.ggml.merges")) {
    if (merges_res->str_array.size() > std::numeric_limits<int32_t>::max())
      return Status::err(ErrorCode::BoundsError, "Too many GGUF merges");
    tok.merges_.build(merges_res->str_array, true);
  }
  return tok;
}

std::vector<std::string> BpeTokenizer::bpe_merge(std::string_view raw_bytes) const {
  std::vector<std::string> word;
  word.reserve(raw_bytes.size());
  for (unsigned char b : raw_bytes) {
    word.push_back(byte_to_utf8_[b]);
  }
  if (word.size() <= 1) return word;

  while (word.size() > 1) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    std::string best_first;
    std::string best_second;
    bool found = false;

    for (size_t i = 0; i + 1 < word.size(); ++i) {
      const std::string key = word[i] + '\x01' + word[i + 1];
      std::optional<int32_t> rank;
      if (!pieces_.ends.empty()) {
        rank = merges_.find(key);
      } else if (const auto it = merge_ranks_.find(key); it != merge_ranks_.end()) {
        rank = it->second;
      }
      if (rank && *rank < best_rank) {
        best_rank = *rank;
        best_first = word[i];
        best_second = word[i + 1];
        found = true;
      }
    }
    if (!found) break;

    std::vector<std::string> next_word;
    next_word.reserve(word.size());
    size_t i = 0;
    while (i < word.size()) {
      if (i + 1 < word.size() && word[i] == best_first && word[i + 1] == best_second) {
        next_word.push_back(best_first + best_second);
        i += 2;
      } else {
        next_word.push_back(std::move(word[i]));
        ++i;
      }
    }
    word = std::move(next_word);
  }
  return word;
}

Result<std::vector<int32_t>> BpeTokenizer::encode(std::string_view text) const {
  std::vector<int32_t> ids;
  size_t pos = 0;
  size_t plain_start = 0;

  auto flush_plain = [&](size_t end) -> Status {
    if (end <= plain_start) return Status::ok();
    const auto segments = pretokenize_segment(text.substr(plain_start, end - plain_start));
    for (std::string_view seg : segments) {
      const auto pieces = bpe_merge(seg);
      for (const std::string& p : pieces) {
        if (auto id = lookup_token(p)) {
          ids.push_back(*id);
        } else {
          // Byte-level fallback across encoded UTF-8 symbols
          size_t idx = 0;
          while (idx < p.size()) {
            const size_t start = idx;
            (void)next_utf8_cp(p, idx);
            if (auto byte_id = lookup_token(std::string_view(p).substr(start, idx - start))) {
              ids.push_back(*byte_id);
            } else if (unk_id_ >= 0) {
              ids.push_back(unk_id_);
            } else {
              return Status::err(ErrorCode::ParseError, "Token missing from vocabulary: " + p);
            }
          }
        }
      }
    }
    return Status::ok();
  };

  while (pos < text.size()) {
    bool matched_added = false;
    for (const auto& at : added_tokens_) {
      if (text.substr(pos, at.content.size()) == at.content) {
        Status st = flush_plain(pos);
        if (!st) return st;
        ids.push_back(at.id);
        pos += at.content.size();
        plain_start = pos;
        matched_added = true;
        break;
      }
    }
    if (!matched_added) ++pos;
  }
  Status st = flush_plain(text.size());
  if (!st) return st;
  return ids;
}

Result<std::string> BpeTokenizer::decode(std::span<const int32_t> token_ids,
                                         bool skip_special_tokens) const {
  std::string out;
  for (int32_t id : token_ids) {
    if (skip_special_tokens && special_ids_.contains(id)) continue;
    const auto piece = token_string(id);
    if (piece.data() == nullptr) {
      return Status::err(ErrorCode::BoundsError,
                         "Token ID not found in vocabulary: " + std::to_string(id));
    }
    if (special_ids_.contains(id)) {
      out += piece;
      continue;
    }
    size_t i = 0;
    while (i < piece.size()) {
      const size_t prev = i;
      const uint32_t cp = next_utf8_cp(piece, i);
      const auto b_it = codepoint_to_byte_.find(cp);
      if (b_it != codepoint_to_byte_.end()) {
        out.push_back(static_cast<char>(b_it->second));
      } else {
        out.append(piece, prev, i - prev);
      }
    }
  }
  return out;
}

}  // namespace aether
