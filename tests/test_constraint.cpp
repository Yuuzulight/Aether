#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "aether/format/json.hpp"
#include "aether/model/constraint.hpp"
#include "aether/tokenizer/bpe_tokenizer.hpp"

namespace {

using namespace aether;

BpeTokenizer make_json_test_tokenizer() {
  // Minimal byte-level BPE vocab containing all printable ASCII 1-char tokens + multi-char tokens.
  std::string json = "{\"model\":{\"vocab\":{";
  int id = 0;
  auto append_tok = [&](const std::string& escaped_key) {
    if (id > 0) json += ",";
    json += "\"" + escaped_key + "\":" + std::to_string(id++);
  };
  append_tok("<unk>");
  append_tok("<|im_end|>");
  append_tok("\\n");
  for (int ch = 32; ch < 127; ++ch) {
    if (ch == ' ') {
      append_tok("\\u0120");
    } else if (ch == '"') {
      append_tok("\\\"");
    } else if (ch == '\\') {
      append_tok("\\\\");
    } else {
      append_tok(std::string(1, static_cast<char>(ch)));
    }
  }
  append_tok("city");
  append_tok("units");
  append_tok("true");
  append_tok("false");
  append_tok("null");
  append_tok("\\\":\\u0120");
  json += "},\"unk_token\":\"<unk>\",\"merges\":[]},\"added_tokens\":["
          "{\"id\":0,\"content\":\"<unk>\",\"special\":true},"
          "{\"id\":1,\"content\":\"<|im_end|>\",\"special\":true}]}";
  auto res = BpeTokenizer::load_from_json_str(json);
  EXPECT_TRUE(res.is_ok()) << res.status().to_string();
  return std::move(res.value());
}

TEST(ConstraintTest, JsonObjectEnforcesSyntaxAndGatesEos) {
  auto tok = make_json_test_tokenizer();
  auto jc_res = JsonConstraint::from_json_object(tok);
  ASSERT_TRUE(jc_res.is_ok()) << jc_res.status().to_string();
  auto& jc = *jc_res.value();

  EXPECT_FALSE(jc.is_complete());
  EXPECT_TRUE(jc.accepts_bytes("{"));
  EXPECT_FALSE(jc.accepts_bytes("["));
  EXPECT_FALSE(jc.accepts_bytes("hello"));

  // Check EOS is masked when incomplete.
  std::vector<float> logits(tok.vocab_size(), 1.0f);
  const int32_t eos[1] = {1};
  jc.mask_logits(logits, eos);
  EXPECT_TRUE(std::isinf(logits[1]) && logits[1] < 0.0f);
  EXPECT_FALSE(jc.accepts_bytes("<|im_end|>"));

  ASSERT_TRUE(jc.accept_bytes("{\"a\": [1, true, \"hi\"]").is_ok());
  EXPECT_FALSE(jc.is_complete());
  EXPECT_FALSE(jc.accepts_bytes(",}"));  // trailing comma invalid
  EXPECT_TRUE(jc.accepts_bytes("}"));

  ASSERT_TRUE(jc.accept_bytes("}").is_ok());
  EXPECT_TRUE(jc.is_complete());
  EXPECT_TRUE(jc.is_closed());

  std::fill(logits.begin(), logits.end(), 1.0f);
  jc.mask_logits(logits, eos);
  EXPECT_TRUE(std::isfinite(logits[1]));  // EOS now allowed!
  EXPECT_FALSE(jc.accepts_bytes("extra"));
}

TEST(ConstraintTest, JsonSchemaEnforcesRequiredEnumIntegerAndAdditionalProperties) {
  auto tok = make_json_test_tokenizer();
  const std::string schema_str = R"({
    "type": "object",
    "properties": {
      "city": {"type": "string"},
      "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
      "days": {"type": "integer"},
      "flags": {"type": "array", "items": {"type": "boolean"}}
    },
    "required": ["city", "days"],
    "additionalProperties": false
  })";
  auto schema_json = parse_json(schema_str);
  ASSERT_TRUE(schema_json.is_ok());

  auto jc_res = JsonConstraint::from_json_schema(tok, schema_json.value());
  ASSERT_TRUE(jc_res.is_ok());
  auto& jc = *jc_res.value();

  ASSERT_TRUE(jc.accept_bytes("{\"city\": \"Tokyo\"").is_ok());
  // Missing required "days" -> '}' must be rejected!
  EXPECT_FALSE(jc.accepts_bytes("}"));
  // Unknown key disallowed by additionalProperties: false!
  EXPECT_FALSE(jc.accepts_bytes(", \"unknown\": 1}"));

  ASSERT_TRUE(jc.accept_bytes(", \"units\": \"").is_ok());
  EXPECT_TRUE(jc.accepts_bytes("celsius\""));
  EXPECT_FALSE(jc.accepts_bytes("kelvin\""));
  ASSERT_TRUE(jc.accept_bytes("celsius\"").is_ok());

  ASSERT_TRUE(jc.accept_bytes(", \"days\": 3").is_ok());
  // Integer must reject '.'!
  EXPECT_FALSE(jc.accepts_bytes(".5"));
  ASSERT_TRUE(jc.accept_bytes(", \"flags\": [true, false]").is_ok());
  EXPECT_TRUE(jc.accepts_bytes("}"));
  ASSERT_TRUE(jc.accept_bytes("}").is_ok());
  EXPECT_TRUE(jc.is_complete());
}

}  // namespace
