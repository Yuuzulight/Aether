#include "aether/server/chat_template.hpp"

#include <algorithm>
#include <cctype>

namespace aether {

namespace {

// UTF-8 constants for DeepSeek special markers (avoid source-encoding ambiguity across compilers)
constexpr std::string_view kDsBos = "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
constexpr std::string_view kDsEos = "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>";
constexpr std::string_view kDsUser = "<\xEF\xBD\x9C" "User\xEF\xBD\x9C>";
constexpr std::string_view kDsAssistant = "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>";

std::string to_lower_ascii(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

bool contains(std::string_view haystack, std::string_view needle) {
  return haystack.find(needle) != std::string_view::npos;
}

}  // namespace

ChatTemplateFamily detect_chat_template(std::string_view raw_jinja,
                                        std::string_view arch_or_model_type) {
  if (!raw_jinja.empty()) {
    if (contains(raw_jinja, "<|start_header_id|>")) {
      return ChatTemplateFamily::Llama3;
    }
    if (contains(raw_jinja, "<start_of_turn>")) {
      return ChatTemplateFamily::Gemma;
    }
    if (contains(raw_jinja, "[INST]")) {
      return ChatTemplateFamily::Mistral;
    }
    if (contains(raw_jinja, "<|end|>") &&
        (contains(raw_jinja, "<|user|>") || contains(raw_jinja, "<|assistant|>"))) {
      return ChatTemplateFamily::Phi3;
    }
    if (contains(raw_jinja, kDsUser) || contains(raw_jinja, "<|User|>") ||
        contains(raw_jinja, kDsBos)) {
      return ChatTemplateFamily::DeepSeek;
    }
    if (contains(raw_jinja, "<|im_start|>")) {
      return ChatTemplateFamily::ChatML;
    }
  }

  const std::string lower = to_lower_ascii(arch_or_model_type);
  if (contains(lower, "gemma")) {
    return ChatTemplateFamily::Gemma;
  }
  if (contains(lower, "llama")) {
    return ChatTemplateFamily::Llama3;
  }
  if (contains(lower, "mistral") || contains(lower, "mixtral")) {
    return ChatTemplateFamily::Mistral;
  }
  if (contains(lower, "phi")) {
    return ChatTemplateFamily::Phi3;
  }
  if (contains(lower, "deepseek")) {
    return ChatTemplateFamily::DeepSeek;
  }
  return ChatTemplateFamily::ChatML;
}

std::string_view chat_template_name(ChatTemplateFamily family) {
  switch (family) {
    case ChatTemplateFamily::ChatML: return "chatml";
    case ChatTemplateFamily::Llama3: return "llama3";
    case ChatTemplateFamily::Gemma: return "gemma";
    case ChatTemplateFamily::Mistral: return "mistral";
    case ChatTemplateFamily::Phi3: return "phi3";
    case ChatTemplateFamily::DeepSeek: return "deepseek";
  }
  return "chatml";
}

std::string format_chat_prompt(ChatTemplateFamily family,
                               const std::vector<ChatMessage>& messages,
                               bool add_generation_prompt) {
  std::string prompt;
  switch (family) {
    case ChatTemplateFamily::ChatML: {
      for (const auto& m : messages) {
        prompt += "<|im_start|>";
        prompt += m.role;
        prompt += "\n";
        prompt += m.content;
        prompt += "<|im_end|>\n";
      }
      if (add_generation_prompt) {
        prompt += "<|im_start|>assistant\n";
      }
      break;
    }

    case ChatTemplateFamily::Llama3: {
      prompt += "<|begin_of_text|>";
      for (const auto& m : messages) {
        prompt += "<|start_header_id|>";
        prompt += m.role;
        prompt += "<|end_header_id|>\n\n";
        prompt += m.content;
        prompt += "<|eot_id|>";
      }
      if (add_generation_prompt) {
        prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n";
      }
      break;
    }

    case ChatTemplateFamily::Gemma: {
      std::string pending_sys;
      for (const auto& m : messages) {
        if (m.role == "system") {
          if (!m.content.empty()) {
            if (!pending_sys.empty()) pending_sys += "\n\n";
            pending_sys += m.content;
          }
          continue;
        }
        const std::string_view gemma_role =
            (m.role == "assistant") ? std::string_view("model") : std::string_view(m.role);
        prompt += "<start_of_turn>";
        prompt += gemma_role;
        prompt += "\n";
        if (m.role == "user" && !pending_sys.empty()) {
          prompt += pending_sys;
          if (!m.content.empty()) {
            prompt += "\n\n";
            prompt += m.content;
          }
          pending_sys.clear();
        } else {
          prompt += m.content;
        }
        prompt += "<end_of_turn>\n";
      }
      if (!pending_sys.empty()) {
        prompt += "<start_of_turn>user\n";
        prompt += pending_sys;
        prompt += "<end_of_turn>\n";
      }
      if (add_generation_prompt) {
        prompt += "<start_of_turn>model\n";
      }
      break;
    }

    case ChatTemplateFamily::Mistral: {
      prompt += "<s>";
      std::string pending_sys;
      for (const auto& m : messages) {
        if (m.role == "system") {
          if (!m.content.empty()) {
            if (!pending_sys.empty()) pending_sys += "\n\n";
            pending_sys += m.content;
          }
          continue;
        }
        if (m.role == "assistant") {
          prompt += " ";
          prompt += m.content;
          prompt += "</s>";
        } else {
          prompt += "[INST] ";
          if (!pending_sys.empty()) {
            prompt += pending_sys;
            if (!m.content.empty()) {
              prompt += "\n\n";
              prompt += m.content;
            }
            pending_sys.clear();
          } else {
            prompt += m.content;
          }
          prompt += " [/INST]";
        }
      }
      if (!pending_sys.empty()) {
        prompt += "[INST] ";
        prompt += pending_sys;
        prompt += " [/INST]";
      }
      break;
    }

    case ChatTemplateFamily::Phi3: {
      for (const auto& m : messages) {
        prompt += "<|";
        prompt += m.role;
        prompt += "|>\n";
        prompt += m.content;
        prompt += "<|end|>\n";
      }
      if (add_generation_prompt) {
        prompt += "<|assistant|>\n";
      }
      break;
    }

    case ChatTemplateFamily::DeepSeek: {
      prompt += kDsBos;
      std::string sys_text;
      for (const auto& m : messages) {
        if (m.role == "system") {
          if (!m.content.empty()) {
            if (!sys_text.empty()) sys_text += "\n\n";
            sys_text += m.content;
          }
        }
      }
      if (!sys_text.empty()) {
        prompt += sys_text;
        prompt += "\n\n";
      }
      for (const auto& m : messages) {
        if (m.role == "system") continue;
        if (m.role == "assistant") {
          prompt += kDsAssistant;
          prompt += m.content;
          prompt += kDsEos;
        } else {
          prompt += kDsUser;
          prompt += m.content;
        }
      }
      if (add_generation_prompt) {
        prompt += kDsAssistant;
      }
      break;
    }
  }
  return prompt;
}

std::vector<std::string> chat_template_stop_sequences(ChatTemplateFamily family) {
  switch (family) {
    case ChatTemplateFamily::ChatML: return {"<|im_end|>"};
    case ChatTemplateFamily::Llama3: return {"<|eot_id|>", "<|end_of_text|>"};
    case ChatTemplateFamily::Gemma: return {"<end_of_turn>"};
    case ChatTemplateFamily::Mistral: return {"</s>"};
    case ChatTemplateFamily::Phi3: return {"<|end|>", "<|endoftext|>"};
    case ChatTemplateFamily::DeepSeek: return {std::string(kDsEos)};
  }
  return {"<|im_end|>"};
}

}  // namespace aether
