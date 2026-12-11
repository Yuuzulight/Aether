#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "aether/tokenizer/bpe_tokenizer.hpp"

namespace {

TEST(TokenizerTest, SupportsStringAndArrayMergesAndSpecialTokens) {
  const std::string tok_json = R"({
    "added_tokens": [
      {"id": 100, "content": "<|endoftext|>", "special": true}
    ],
    "model": {
      "type": "BPE",
      "unk_token": null,
      "vocab": {
        "h": 0, "e": 1, "l": 2, "o": 3, "Ġ": 4, "w": 5, "r": 6, "d": 7,
        "he": 8, "ll": 9, "hello": 10, "Ġworld": 11, "lo": 12, "hel": 13,
        "Ġw": 14, "or": 15, "ld": 16, "Ġwor": 17, "Ġworl": 18
      },
      "merges": [
        "h e",
        ["l", "l"],
        "he l",
        "l o",
        ["hel", "lo"],
        "Ġ w",
        "o r",
        "Ġw or",
        ["l", "d"],
        "Ġwor l",
        ["Ġworl", "d"]
      ]
    }
  })";

  auto tok_res = aether::BpeTokenizer::load_from_json_str(tok_json);
  ASSERT_TRUE(tok_res.is_ok()) << tok_res.status().to_string();
  const auto& tok = tok_res.value();

  auto ids = tok.encode("hello world<|endoftext|>");
  ASSERT_TRUE(ids.is_ok()) << ids.status().to_string();
  const std::vector<int32_t> expected = {10, 11, 100};
  EXPECT_EQ(ids.value(), expected);

  auto dec_with_special = tok.decode(ids.value(), false);
  ASSERT_TRUE(dec_with_special.is_ok());
  EXPECT_EQ(dec_with_special.value(), "hello world<|endoftext|>");

  auto dec_no_special = tok.decode(ids.value(), true);
  ASSERT_TRUE(dec_no_special.is_ok());
  EXPECT_EQ(dec_no_special.value(), "hello world");
}

}  // namespace
