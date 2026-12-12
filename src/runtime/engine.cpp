#include "aether/runtime/engine.hpp"

#include <algorithm>
#include <chrono>

#include "aether/backend/factory.hpp"

namespace aether {

Result<std::unique_ptr<InferenceEngine>> InferenceEngine::load(
    const std::filesystem::path& model_path, EngineOptions options) {
  std::error_code ec;
  const bool is_gguf = std::filesystem::is_regular_file(model_path, ec) &&
                       (model_path.extension() == ".gguf" || model_path.extension() == ".GGUF");
  const bool is_dir = std::filesystem::is_directory(model_path, ec);
  if (!is_gguf && !is_dir) {
    return Status::err(ErrorCode::InvalidArgument,
                       "Model path must be a Hugging Face directory or a .gguf file: " +
                           model_path.string());
  }

  auto engine = std::make_unique<InferenceEngine>();
  engine->options_ = options;
  engine->backend_ = std::make_unique<CpuBackend>(options.num_threads);

  if (is_gguf) {
    auto gf_res = GgufFile::open(model_path);
    if (!gf_res) return gf_res.status();
    auto cfg_res = ModelConfig::load_from_gguf(*gf_res.value());
    if (!cfg_res) return cfg_res.status();
    auto model_res = DenseTransformerModel::load_from_gguf(cfg_res.value(), *gf_res.value());
    if (!model_res) return model_res.status();

    engine->gguf_ = std::move(gf_res.value());
    engine->config_ = std::move(cfg_res.value());
    engine->model_ = std::move(model_res.value());
    if (auto tok_res = BpeTokenizer::load_from_gguf(*engine->gguf_); tok_res) {
      engine->tokenizer_ = std::move(tok_res.value());
    }
    engine->memory_manager_.record_mapped_model(engine->gguf_->file_size());
  } else {
    auto cfg_res = ModelConfig::load_from_file(model_path / "config.json");
    if (!cfg_res) return cfg_res.status();
    auto archive_res = SafetensorsArchive::open(model_path);
    if (!archive_res) return archive_res.status();

    std::optional<QuantManifest> quant_manifest;
    const auto q_path = model_path / "aether_quant.json";
    if (std::filesystem::exists(q_path, ec)) {
      auto qm = QuantManifest::load(q_path);
      if (!qm) return qm.status();
      quant_manifest = std::move(qm.value());
    }

    auto model_res = DenseTransformerModel::load(
        cfg_res.value(), *archive_res.value(), quant_manifest ? &(*quant_manifest) : nullptr);
    if (!model_res) return model_res.status();

    engine->config_ = std::move(cfg_res.value());
    engine->archive_ = std::move(archive_res.value());
    engine->quant_manifest_ = std::move(quant_manifest);
    engine->model_ = std::move(model_res.value());

    const auto tok_path = model_path / "tokenizer.json";
    if (std::filesystem::exists(tok_path, ec)) {
      auto tok_res = BpeTokenizer::load_from_file(tok_path);
      if (!tok_res) return tok_res.status();
      engine->tokenizer_ = std::move(tok_res.value());
    }
    engine->memory_manager_.record_mapped_model(engine->archive_->total_mapped_bytes());
  }

  const bool want_cuda =
      (options.device == DeviceSelection::Cuda) || (options.device == DeviceSelection::Auto);
  if (want_cuda && (engine->archive_ || engine->gguf_)) {
    auto cb = CudaBackend::create(0);
    if (cb) {
      auto runner = engine->archive_
                        ? CudaModelRunner::create(
                              *cb.value(), engine->config_, *engine->archive_,
                              std::max(1, options.context_limit), options.vram_budget_bytes,
                              engine->quant_manifest_ ? &(*engine->quant_manifest_) : nullptr)
                        : CudaModelRunner::create_from_gguf(
                              *cb.value(), engine->config_, *engine->gguf_,
                              std::max(1, options.context_limit), options.vram_budget_bytes);
      if (runner) {
        engine->cuda_backend_ = std::move(cb.value());
        engine->cuda_runner_ = std::move(runner.value());
        engine->memory_manager_.record_vram_allocation(engine->cuda_runner_->allocated_vram_bytes());
      } else if (options.device == DeviceSelection::Cuda) {
        return runner.status();
      }
    } else if (options.device == DeviceSelection::Cuda) {
      return cb.status();
    }
  } else if (options.device == DeviceSelection::Metal ||
             options.device == DeviceSelection::Hip ||
             options.device == DeviceSelection::Vulkan) {
    const DeviceType dt = (options.device == DeviceSelection::Metal)
                              ? DeviceType::Metal
                              : (options.device == DeviceSelection::Hip) ? DeviceType::Hip
                                                                       : DeviceType::Vulkan;
    auto b_res = create_backend(dt, 0, options.num_threads);
    if (!b_res) return b_res.status();
    return Status::err(ErrorCode::Unimplemented,
                       "Selected backend initialized (" + b_res.value()->device_info().name +
                           "), full transformer runner integration awaits SPIR-V/HSACO/Metal runner wiring");
  }

  return engine;
}

std::string InferenceEngine::active_device_name() const {
  if (cuda_backend_ && cuda_runner_) return cuda_backend_->device_info().name;
  return backend_->device_info().name;
}

Result<std::vector<float>> InferenceEngine::forward(std::span<const int32_t> prompt_tokens,
                                                    std::vector<LayerStats>* layer_stats_out,
                                                    const std::atomic<bool>* cancel_flag) {
  if (prompt_tokens.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "forward requires non-empty prompt_tokens");
  }

  std::vector<float> logits(static_cast<size_t>(config_.vocab_size), 0.0f);
  if (cuda_runner_ && !layer_stats_out) {
    if (static_cast<int32_t>(prompt_tokens.size()) > cuda_runner_->max_seq_len()) {
      return Status::err(ErrorCode::BoundsError, "Prompt exceeds CUDA runner context_limit");
    }
    cuda_runner_->reset_kv();
    Status st = cuda_runner_->forward_sequence(prompt_tokens, logits, cancel_flag);
    if (!st) return st;
    return logits;
  }

  const int32_t needed_ctx = std::max(options_.context_limit, static_cast<int32_t>(prompt_tokens.size()));
  auto state_res = SequenceState::create_dense_kv(config_, needed_ctx);
  if (!state_res) return state_res.status();
  SequenceState state = std::move(state_res.value());
  memory_manager_.record_ram_state(state.total_byte_size());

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
  const bool use_cuda = cuda_runner_ && total_needed <= cuda_runner_->max_seq_len();

  std::unique_ptr<SequenceState> cpu_state;
  if (use_cuda) {
    cuda_runner_->reset_kv();
  } else {
    const int32_t ctx_cap = std::max(options_.context_limit, total_needed);
    auto state_res = SequenceState::create_dense_kv(config_, ctx_cap);
    if (!state_res) return state_res.status();
    cpu_state = std::make_unique<SequenceState>(std::move(state_res.value()));
    memory_manager_.record_ram_state(cpu_state->total_byte_size());
  }

  GenerationResult res;
  res.prompt_tokens.assign(prompt_tokens.begin(), prompt_tokens.end());
  res.device_name = use_cuda ? cuda_backend_->device_info().name : backend_->device_info().name;

  std::vector<float> logits(static_cast<size_t>(config_.vocab_size), 0.0f);
  Sampler sampler(sampling);

  const auto t_start = std::chrono::steady_clock::now();
  Status st = use_cuda
                  ? cuda_runner_->forward_sequence(prompt_tokens, logits, cancel_flag)
                  : model_.forward_sequence(*backend_, prompt_tokens, *cpu_state, logits, cancel_flag);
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
      if (use_cuda) {
        st = cuda_runner_->forward_token(next_tok, cuda_runner_->seq_len(), logits, cancel_flag);
      } else {
        st = model_.forward_token(*backend_, next_tok, cpu_state->seq_len(), *cpu_state, logits, cancel_flag);
      }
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
