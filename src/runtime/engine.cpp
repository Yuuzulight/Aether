#include "aether/runtime/engine.hpp"

#include <algorithm>
#include <chrono>

namespace aether {

Result<std::unique_ptr<InferenceEngine>> InferenceEngine::load(
    const std::filesystem::path& model_dir, EngineOptions options) {
  std::error_code ec;
  if (!std::filesystem::is_directory(model_dir, ec)) {
    return Status::err(ErrorCode::InvalidArgument,
                       "Model path must be a Hugging Face model directory: " + model_dir.string());
  }

  auto cfg_res = ModelConfig::load_from_file(model_dir / "config.json");
  if (!cfg_res) return cfg_res.status();

  auto archive_res = SafetensorsArchive::open(model_dir);
  if (!archive_res) return archive_res.status();

  auto model_res = DenseTransformerModel::load(cfg_res.value(), *archive_res.value());
  if (!model_res) return model_res.status();

  auto engine = std::make_unique<InferenceEngine>();
  engine->options_ = options;
  engine->config_ = std::move(cfg_res.value());
  engine->archive_ = std::move(archive_res.value());
  engine->backend_ = std::make_unique<CpuBackend>(options.num_threads);
  engine->model_ = std::move(model_res.value());

  const auto tok_path = model_dir / "tokenizer.json";
  if (std::filesystem::exists(tok_path, ec)) {
    auto tok_res = BpeTokenizer::load_from_file(tok_path);
    if (!tok_res) return tok_res.status();
    engine->tokenizer_ = std::move(tok_res.value());
  }

  engine->memory_manager_.record_mapped_model(engine->archive_->total_mapped_bytes());
  return engine;
}

Result<std::vector<float>> InferenceEngine::forward(std::span<const int32_t> prompt_tokens,
                                                    std::vector<LayerStats>* layer_stats_out,
                                                    const std::atomic<bool>* cancel_flag) {
  if (prompt_tokens.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "forward requires non-empty prompt_tokens");
  }
  const int32_t needed_ctx = std::max(options_.context_limit, static_cast<int32_t>(prompt_tokens.size()));
  auto state_res = SequenceState::create_dense_kv(config_, needed_ctx);
  if (!state_res) return state_res.status();
  SequenceState state = std::move(state_res.value());
  memory_manager_.record_ram_state(state.total_byte_size());

  std::vector<float> logits(static_cast<size_t>(config_.vocab_size), 0.0f);
  LayerStatsCallback cb = nullptr;
  if (layer_stats_out) {
    layer_stats_out->clear();
    cb = [layer_stats_out](const LayerStats& ls) { layer_stats_out->push_back(ls); };
  }

  Status st = model_.forward_sequence(*backend_, prompt_tokens, state, logits, cancel_flag, cb);
  if (!st) return st;
  return logits;
}

Result<GenerationResult> InferenceEngine::generate(
    std::span<const int32_t> prompt_tokens, int32_t max_new_tokens, SamplingParams sampling,
    const std::function<void(int32_t, std::string_view)>& on_token,
    const std::atomic<bool>* cancel_flag) {
  if (prompt_tokens.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "generate requires non-empty prompt_tokens");
  }
  if (max_new_tokens < 0) {
    return Status::err(ErrorCode::InvalidArgument, "max_new_tokens must be >= 0");
  }

  const int32_t total_needed =
      static_cast<int32_t>(prompt_tokens.size()) + std::max(1, max_new_tokens);
  const int32_t ctx_cap = std::max(options_.context_limit, total_needed);
  auto state_res = SequenceState::create_dense_kv(config_, ctx_cap);
  if (!state_res) return state_res.status();
  SequenceState state = std::move(state_res.value());
  memory_manager_.record_ram_state(state.total_byte_size());

  GenerationResult res;
  res.prompt_tokens.assign(prompt_tokens.begin(), prompt_tokens.end());

  std::vector<float> logits(static_cast<size_t>(config_.vocab_size), 0.0f);
  Sampler sampler(sampling);

  const auto t_start = std::chrono::steady_clock::now();
  Status st = model_.forward_sequence(*backend_, prompt_tokens, state, logits, cancel_flag);
  if (!st) return st;
  const auto t_prefill_done = std::chrono::steady_clock::now();
  res.prefill_ms =
      std::chrono::duration<double, std::milli>(t_prefill_done - t_start).count();
  res.prefill_tok_per_sec =
      res.prefill_ms > 0.0 ? (static_cast<double>(prompt_tokens.size()) / (res.prefill_ms / 1000.0)) : 0.0;

  std::vector<int32_t> history(prompt_tokens.begin(), prompt_tokens.end());
  const auto t_decode_start = std::chrono::steady_clock::now();

  for (int32_t step = 0; step < max_new_tokens; ++step) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      return Status::err(ErrorCode::Cancelled, "Generation cancelled");
    }
    auto tok_res = sampler.sample(logits, history);
    if (!tok_res) return tok_res.status();
    const int32_t next_tok = tok_res.value();

    if (step == 0) {
      const auto t_first = std::chrono::steady_clock::now();
      res.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
    }

    res.generated_tokens.push_back(next_tok);
    history.push_back(next_tok);

    std::string piece;
    if (tokenizer_) {
      int32_t single[1] = {next_tok};
      auto dec = tokenizer_->decode(single, false);
      if (dec) piece = std::move(dec.value());
    }
    if (on_token) on_token(next_tok, piece);

    if (config_.is_eos(next_tok)) break;
    if (step + 1 < max_new_tokens) {
      const int32_t pos = state.seq_len();
      st = model_.forward_token(*backend_, next_tok, pos, state, logits, cancel_flag);
      if (!st) return st;
    }
  }

  const auto t_decode_end = std::chrono::steady_clock::now();
  res.decode_ms =
      std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
  if (res.ttft_ms == 0.0) res.ttft_ms = res.prefill_ms;
  res.decode_tok_per_sec =
      (res.decode_ms > 0.0 && !res.generated_tokens.empty())
          ? (static_cast<double>(res.generated_tokens.size()) / (res.decode_ms / 1000.0))
          : 0.0;

  if (tokenizer_ && !res.generated_tokens.empty()) {
    auto dec = tokenizer_->decode(res.generated_tokens, true);
    if (dec) res.generated_text = std::move(dec.value());
  }
  res.memory_stats = memory_manager_.stats();
  return res;
}

}  // namespace aether
