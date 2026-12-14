#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace aether {

enum class ChatTemplateFamily {
  ChatML,
  Llama3,
  Gemma,
  Mistral,
  Phi3,
  DeepSeek,
};

struct ChatMessage {
  std::string role;
  std::string content;
};

// Detects the chat template family from raw Jinja template text and fallback model_type/arch.
ChatTemplateFamily detect_chat_template(std::string_view raw_jinja,
                                        std::string_view arch_or_model_type);

// Canonical identifier used in /props and telemetry ("chatml", "llama3", "gemma", ...).
std::string_view chat_template_name(ChatTemplateFamily family);

// Formats a conversation into a model prompt according to the selected template family.
std::string format_chat_prompt(ChatTemplateFamily family,
                               const std::vector<ChatMessage>& messages,
                               bool add_generation_prompt = true);

// Default stop sequences associated with each chat template family.
std::vector<std::string> chat_template_stop_sequences(ChatTemplateFamily family);

}  // namespace aether
