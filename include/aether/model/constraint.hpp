#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "aether/core/status.hpp"
#include "aether/format/json.hpp"
#include "aether/tokenizer/bpe_tokenizer.hpp"

namespace aether {

// Stateful token-level constraint applied during autoregressive decoding.
class TokenConstraint {
 public:
  virtual ~TokenConstraint() = default;

  // True when the accepted token prefix already forms a complete valid output.
  virtual bool is_complete() const = 0;

  // True when output is unambiguously terminated (e.g. closing brace of root object/array).
  virtual bool is_closed() const { return is_complete(); }

  // Masks logits of disallowed tokens to -infinity; preserves EOS tokens iff is_complete().
  virtual void mask_logits(std::span<float> logits, std::span<const int32_t> eos_ids) const = 0;

  // Advances internal parser state by the accepted token.
  virtual Status accept_token(int32_t token_id) = 0;
};

// Deterministic JSON / JSON-Schema incremental constraint with pre-indexed vocab buckets.
class JsonConstraint final : public TokenConstraint {
 public:
  static Result<std::unique_ptr<JsonConstraint>> from_json_object(const BpeTokenizer& tok);
  static Result<std::unique_ptr<JsonConstraint>> from_json_schema(const BpeTokenizer& tok,
                                                                  const JsonValue& schema);

  ~JsonConstraint() override;

  bool is_complete() const override;
  bool is_closed() const override;
  void mask_logits(std::span<float> logits, std::span<const int32_t> eos_ids) const override;
  Status accept_token(int32_t token_id) override;

  // Exposed for deterministic testing with synthetic byte sequences.
  bool accepts_bytes(std::string_view bytes) const;
  Status accept_bytes(std::string_view bytes);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  explicit JsonConstraint(std::unique_ptr<Impl> impl);
};

}  // namespace aether
