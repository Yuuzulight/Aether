#include <gtest/gtest.h>

#include "aether/server/chat_template.hpp"

namespace {

using namespace aether;

TEST(ChatTemplateTest, DetectsAllSixFamiliesFromJinjaAndFallback) {
  EXPECT_EQ(detect_chat_template("...<|start_header_id|>...", ""), ChatTemplateFamily::Llama3);
  EXPECT_EQ(detect_chat_template("...<start_of_turn>...", ""), ChatTemplateFamily::Gemma);
  EXPECT_EQ(detect_chat_template("...[INST]...", ""), ChatTemplateFamily::Mistral);
  EXPECT_EQ(detect_chat_template("...<|user|>\n...<|end|>", ""), ChatTemplateFamily::Phi3);
  EXPECT_EQ(detect_chat_template("...<|User|>...", ""), ChatTemplateFamily::DeepSeek);
  EXPECT_EQ(detect_chat_template("...<|im_start|>...", ""), ChatTemplateFamily::ChatML);

  // Architecture / model_type fallbacks
  EXPECT_EQ(detect_chat_template("", "gemma2"), ChatTemplateFamily::Gemma);
  EXPECT_EQ(detect_chat_template("", "llama"), ChatTemplateFamily::Llama3);
  EXPECT_EQ(detect_chat_template("", "MistralForCausalLM"), ChatTemplateFamily::Mistral);
  EXPECT_EQ(detect_chat_template("", "phi3"), ChatTemplateFamily::Phi3);
  EXPECT_EQ(detect_chat_template("", "deepseek_v2"), ChatTemplateFamily::DeepSeek);
  EXPECT_EQ(detect_chat_template("", "qwen3"), ChatTemplateFamily::ChatML);

  EXPECT_EQ(chat_template_name(ChatTemplateFamily::ChatML), "chatml");
  EXPECT_EQ(chat_template_name(ChatTemplateFamily::Llama3), "llama3");
  EXPECT_EQ(chat_template_name(ChatTemplateFamily::Gemma), "gemma");
  EXPECT_EQ(chat_template_name(ChatTemplateFamily::Mistral), "mistral");
  EXPECT_EQ(chat_template_name(ChatTemplateFamily::Phi3), "phi3");
  EXPECT_EQ(chat_template_name(ChatTemplateFamily::DeepSeek), "deepseek");
}

TEST(ChatTemplateTest, FormatsEachFamilyAndFoldsSystemPrompts) {
  const std::vector<ChatMessage> msgs = {
      {"system", "Be concise."},
      {"user", "Hi"},
      {"assistant", "Hello!"},
      {"user", "2+2?"},
  };

  const std::string chatml = format_chat_prompt(ChatTemplateFamily::ChatML, msgs, true);
  EXPECT_NE(chatml.find("<|im_start|>system\nBe concise.<|im_end|>\n"), std::string::npos);
  EXPECT_TRUE(chatml.ends_with("<|im_start|>assistant\n"));

  const std::string llama3 = format_chat_prompt(ChatTemplateFamily::Llama3, msgs, true);
  EXPECT_TRUE(llama3.starts_with("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nBe concise.<|eot_id|>"));
  EXPECT_TRUE(llama3.ends_with("<|start_header_id|>assistant<|end_header_id|>\n\n"));

  // Gemma has no system role -> folded into first user turn; assistant mapped to model.
  const std::string gemma = format_chat_prompt(ChatTemplateFamily::Gemma, msgs, true);
  EXPECT_EQ(gemma.find("<start_of_turn>system"), std::string::npos);
  EXPECT_NE(gemma.find("<start_of_turn>user\nBe concise.\n\nHi<end_of_turn>\n"), std::string::npos);
  EXPECT_NE(gemma.find("<start_of_turn>model\nHello!<end_of_turn>\n"), std::string::npos);
  EXPECT_TRUE(gemma.ends_with("<start_of_turn>model\n"));

  // Mistral folds system prompt into first [INST] ... [/INST] block.
  const std::string mistral = format_chat_prompt(ChatTemplateFamily::Mistral, msgs, true);
  EXPECT_TRUE(mistral.starts_with("<s>[INST] Be concise.\n\nHi [/INST] Hello!</s>[INST] 2+2? [/INST]"));

  const std::string phi3 = format_chat_prompt(ChatTemplateFamily::Phi3, msgs, true);
  EXPECT_NE(phi3.find("<|system|>\nBe concise.<|end|>\n<|user|>\nHi<|end|>\n"), std::string::npos);
  EXPECT_TRUE(phi3.ends_with("<|assistant|>\n"));

  const std::string ds = format_chat_prompt(ChatTemplateFamily::DeepSeek, msgs, true);
  EXPECT_NE(ds.find("Be concise.\n\n"), std::string::npos);
  EXPECT_FALSE(chat_template_stop_sequences(ChatTemplateFamily::DeepSeek).empty());
}

}  // namespace
