#include "aether/runtime/engine.hpp"
#include <cmath>
#include "aether/format/json.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <sstream>

#include "aether/backend/factory.hpp"

namespace aether {

namespace {

Result<std::unique_ptr<ExpertScheduler>> make_scheduler(const std::string& policy,
                                                        const ModelConfig& cfg,
                                                        const EngineOptions& opts) {
  SchedulerConfig sc;
  sc.num_layers = std::max(1, cfg.num_hidden_layers);
  sc.experts_per_layer = std::max(1, cfg.num_local_experts);
  if (opts.vram_budget_bytes > 0 && sc.expert_bytes > 0) {
    sc.vram_expert_capacity = std::max<size_t>(1, static_cast<size_t>(opts.vram_budget_bytes / sc.expert_bytes));
  }
  if (opts.ram_budget_bytes > 0 && sc.expert_bytes > 0) {
    sc.ram_expert_capacity = std::max<size_t>(1, static_cast<size_t>(opts.ram_budget_bytes / sc.expert_bytes));
  }
  if (policy == "static") return std::unique_ptr<ExpertScheduler>(std::make_unique<StaticLayerPlacementScheduler>(sc));
  if (policy == "lru") return std::unique_ptr<ExpertScheduler>(std::make_unique<LruExpertScheduler>(sc));
  if (policy == "lfu") return std::unique_ptr<ExpertScheduler>(std::make_unique<LfuExpertScheduler>(sc));
  if (policy == "cost_aware") return std::unique_ptr<ExpertScheduler>(std::make_unique<CostAwareAdaptiveScheduler>(sc));
  if (policy == "predictive" || policy.empty()) {
    return std::unique_ptr<ExpertScheduler>(std::make_unique<PredictiveCoActivationScheduler>(sc));
  }
  return Status::err(ErrorCode::InvalidArgument, "Unknown scheduler policy: " + policy);
}

}  // namespace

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
  engine->memory_manager_.set_budget(
      TierBudget{options.vram_budget_bytes, options.ram_budget_bytes, options.nvme_budget_bytes});

  if (is_gguf) {
    auto gf_res = GgufFile::open(model_path);
    if (!gf_res) return gf_res.status();
    auto cfg_res = ModelConfig::load_from_gguf(*gf_res.value());
    if (!cfg_res) return cfg_res.status();
    if (cfg_res.value().is_moe()) {
      // GGUF slabs are mapped directly by the CUDA runner below.
    } else if (cfg_res.value().is_qwen35_hybrid()) {
      auto q35_res = HybridTransformerModel::load_qwen35_gguf(cfg_res.value(), *gf_res.value());
      if (!q35_res) return q35_res.status();
      engine->hybrid_model_ = std::move(q35_res.value());
    } else {
      auto model_res = DenseTransformerModel::load_from_gguf(cfg_res.value(), *gf_res.value());
      if (!model_res) return model_res.status();
      engine->model_ = std::move(model_res.value());
    }

    engine->gguf_ = std::move(gf_res.value());
    engine->config_ = std::move(cfg_res.value());
    if (auto tok_res = BpeTokenizer::load_from_gguf(*engine->gguf_); tok_res) {
      engine->tokenizer_ = std::move(tok_res.value());
      engine->gguf_->release_tokenizer_arrays();
    }
    if (auto ct = engine->gguf_->get_string("tokenizer.chat_template"); ct) {
      engine->chat_template_raw_ = ct.value();
    }
    engine->memory_manager_.record_mapped_model(engine->gguf_->file_size());
    if (options.ram_budget_bytes > 0 && engine->gguf_->file_size() > options.ram_budget_bytes) {
      engine->memory_manager_.record_nvme_backed(engine->gguf_->file_size() - options.ram_budget_bytes);
    }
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

    if (cfg_res.value().is_moe()) {
      auto moe_res = HybridTransformerModel::load_moe(cfg_res.value(), *archive_res.value());
      if (!moe_res) return moe_res.status();
      engine->hybrid_model_ = std::move(moe_res.value());
    } else {
      auto model_res = DenseTransformerModel::load(
          cfg_res.value(), *archive_res.value(), quant_manifest ? &(*quant_manifest) : nullptr);
      if (!model_res) return model_res.status();
      engine->model_ = std::move(model_res.value());
    }

    engine->config_ = std::move(cfg_res.value());
    engine->archive_ = std::move(archive_res.value());
    engine->quant_manifest_ = std::move(quant_manifest);

    const auto tok_path = model_path / "tokenizer.json";
    if (std::filesystem::exists(tok_path, ec)) {
      auto tok_res = BpeTokenizer::load_from_file(tok_path);
      if (!tok_res) return tok_res.status();
      engine->tokenizer_ = std::move(tok_res.value());
    }
    const auto tok_cfg_path = model_path / "tokenizer_config.json";
    if (std::filesystem::exists(tok_cfg_path, ec)) {
      std::ifstream tcf(tok_cfg_path, std::ios::binary);
      if (tcf) {
        std::ostringstream tss;
        tss << tcf.rdbuf();
        auto tcj = parse_json(tss.str());
        if (tcj) {
          if (const auto* ct = tcj.value().get("chat_template"); ct && ct->is_string()) {
            engine->chat_template_raw_ = ct->as_string();
          }
        }
      }
    }
    const uint64_t mapped_bytes = engine->archive_->total_mapped_bytes();
    engine->memory_manager_.record_mapped_model(mapped_bytes);
    if (options.ram_budget_bytes > 0 && mapped_bytes > options.ram_budget_bytes) {
      engine->memory_manager_.record_nvme_backed(mapped_bytes - options.ram_budget_bytes);
    }
  }

  auto sched_res = make_scheduler(options.scheduler_policy, engine->config_, options);
  if (!sched_res) return sched_res.status();
  engine->scheduler_ = std::move(sched_res.value());

  if (options.cuda_f16_kv &&
      (options.device != DeviceSelection::Cuda || options.kv_quant != QuantFormat::None))
    return Status::err(ErrorCode::InvalidArgument, "F16 KV requires explicit CUDA and no KV quantization");
  const CudaKV storage = options.cuda_f16_kv ? CudaKV::F16 :
      options.kv_quant == QuantFormat::AQ4_0 ? CudaKV::AQ4 : CudaKV::F32;
  const bool kv_q8 = (options.kv_quant == QuantFormat::AQ8_0);
  const bool want_cuda =
      (options.device == DeviceSelection::Cuda) || (options.device == DeviceSelection::Auto);
  const bool allow_cuda =
      !engine->hybrid_model_ || engine->config_.is_qwen35_hybrid() || engine->config_.is_moe();
  if (want_cuda && allow_cuda && (engine->archive_ || engine->gguf_)) {
    auto cb = CudaBackend::create(0);
    if (cb) {
      auto runner = engine->archive_
                        ? CudaModelRunner::create(
                              *cb.value(), engine->config_, *engine->archive_,
                              std::max(1, options.context_limit), options.vram_budget_bytes,
                              engine->quant_manifest_ ? &(*engine->quant_manifest_) : nullptr, kv_q8,
                              options.ram_budget_bytes, storage)
                        : CudaModelRunner::create_from_gguf(
                              *cb.value(), engine->config_, *engine->gguf_,
                              std::max(1, options.context_limit), options.vram_budget_bytes, kv_q8,
                              options.ram_budget_bytes, storage);
      if (runner) {
        engine->cuda_backend_ = std::move(cb.value());
        engine->cuda_runner_ = std::move(runner.value());
        engine->cuda_runner_->enable_expert_prefetch(options.prefetch_experts);
        engine->cuda_runner_->set_expert_scheduler(engine->scheduler_.get());
        engine->memory_manager_.record_vram_allocation(engine->cuda_runner_->allocated_vram_bytes());
      } else if (options.device == DeviceSelection::Cuda || (is_gguf && engine->config_.is_moe())) {
        return runner.status();
      }
    } else if (options.device == DeviceSelection::Cuda || (is_gguf && engine->config_.is_moe())) {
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
    engine->backend_ = std::move(b_res.value());
  }

  if (is_gguf && engine->config_.is_moe() && !engine->cuda_runner_)
    return Status::err(ErrorCode::Unimplemented, "GGUF MoE requires CUDA");
  if (!options.engram_path.empty()) {
    Status est = engine->attach_engram(options.engram_path, options.engram_ram_budget_bytes,
                                       options.engram_vram_budget_bytes);
    if (!est) return est;
  }

  return engine;
}

void InferenceEngine::set_tier_budget(TierBudget budget) {
  memory_manager_.set_budget(budget);
  options_.vram_budget_bytes = budget.vram_bytes;
  options_.ram_budget_bytes = budget.ram_bytes;
  options_.nvme_budget_bytes = budget.nvme_bytes;
  if (cuda_runner_) {
    (void)cuda_runner_->resize_moe_budget(budget.vram_bytes, budget.ram_bytes);
    memory_manager_.record_vram_allocation(cuda_runner_->allocated_vram_bytes());
  }
  if (engram_) {
    (void)engram_->resize_budget(options_.engram_vram_budget_bytes,
                                 options_.engram_ram_budget_bytes > 0
                                     ? options_.engram_ram_budget_bytes
                                     : budget.ram_bytes);
  }
}

Status InferenceEngine::attach_engram(const std::filesystem::path& path, uint64_t ram_budget_bytes,
                                      uint64_t vram_budget_bytes) {
  const uint64_t eff_ram =
      ram_budget_bytes > 0 ? ram_budget_bytes
                           : (options_.engram_ram_budget_bytes > 0 ? options_.engram_ram_budget_bytes
                                                                  : options_.ram_budget_bytes);
  const uint64_t eff_vram = vram_budget_bytes > 0 ? vram_budget_bytes : options_.engram_vram_budget_bytes;
  auto rt = StandaloneEngramRuntime::load(path, eff_ram, eff_vram, cuda_backend_.get(),
                                          tokenizer_ ? &(*tokenizer_) : nullptr);
  if (!rt) return rt.status();
  if (rt.value()->config().hidden_size != config_.hidden_size) {
    return Status::err(ErrorCode::InvalidArgument,
                       "Standalone Engram hidden_size mismatch with loaded model");
  }
  engram_ = std::move(rt.value());
  options_.engram_path = path;
  options_.engram_ram_budget_bytes = eff_ram;
  options_.engram_vram_budget_bytes = eff_vram;
  if (cuda_runner_) cuda_runner_->set_engram_runtime(engram_.get());
  kv_tokens_.clear();
  if (cpu_kv_state_) cpu_kv_state_->set_seq_len(0);
  return Status::ok();
}

Status InferenceEngine::register_loras(const std::vector<std::filesystem::path>& paths) {
  std::vector<OutputLora> candidates(paths.size());
  for (size_t i = 0; i < paths.size(); ++i) {
    auto st = candidates[i].load(paths[i], config_);
    if (!st) return st;
    for (const auto& p : candidates[i].pairs()) {
      if (p.layer < 0) continue;
      bool present = true;
      if (cuda_runner_) {
        const auto& layer = cuda_runner_->layers_[p.layer];
        present = p.matches_layer(layer.is_delta_net, layer.is_moe, layer.shared_inter_size,
                                  layer.shared_gate_scalar.ptr != 0);
      }
      if (hybrid_model_) {
        const auto& layer = hybrid_model_->layers_[p.layer];
        const auto& moe = layer.moe_ffn;
        present &= p.matches_layer(bool(layer.qwen35_delta), layer.ffn_kind == LayerFfnKind::RoutedMoe,
            moe.has_shared_expert ? moe.shared_expert.gate_proj.shape[0] : 0, moe.has_shared_expert_gate);
      }
      if (!present)
        return Status::err(ErrorCode::InvalidArgument, "LoRA projection absent from layer");
    }
  }
  auto st = set_lora_scales(std::vector<float>(adapters_.size(), 0));
  if (st) adapters_ = std::move(candidates);
  return st;
}

Status InferenceEngine::set_lora_scales(std::span<const float> scales) {
  if (scales.size() != adapters_.size())
    return Status::err(ErrorCode::InvalidArgument, "Invalid adapter count");
  bool active = false;
  for (float scale : scales) {
    if (!std::isfinite(scale)) return Status::err(ErrorCode::InvalidArgument, "Invalid adapter scale");
    active |= scale != 0;
  }
  for (size_t i = 0; i < scales.size(); ++i) {
    if (!scales[i]) continue;
    for (const auto& pair : adapters_[i].pairs()) {
      float factor = scales[i] * pair.multiplier;
      if (!std::isfinite(factor) || std::any_of(pair.b.begin(), pair.b.end(),
            [factor](float v) { return !std::isfinite(v * factor); }))
        return Status::err(ErrorCode::InvalidArgument, "LoRA scale overflow");
    }
  }
  if (cuda_runner_) {
    auto st = cuda_runner_->select_loras(adapters_, scales);
    if (!st) return st;
    memory_manager_.record_vram_allocation(cuda_runner_->allocated_vram_bytes());
  }
  for (size_t i = 0; i < scales.size(); ++i) adapters_[i].scale = scales[i];
  std::span<const OutputLora> selected;
  if (active) selected = adapters_;
  model_.adapters_ = selected;
  if (hybrid_model_) hybrid_model_->adapters_ = selected;
  kv_tokens_.clear();
  prefix_logits_.clear();
  hybrid_delta_.clear();
  cpu_kv_state_.reset();
  return Status::ok();
}

void InferenceEngine::detach_engram() {
  if (cuda_runner_) cuda_runner_->set_engram_runtime(nullptr);
  engram_.reset();
  options_.engram_path.clear();
  kv_tokens_.clear();
  if (cpu_kv_state_) cpu_kv_state_->set_seq_len(0);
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
  kv_tokens_.clear();
  if (cpu_kv_state_) cpu_kv_state_->set_seq_len(0);
  if (engram_) engram_->reset_state();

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

  if (gguf_ && config_.is_moe())
    return Status::err(ErrorCode::Unimplemented, "GGUF MoE requires CUDA without layer stats");
  const int32_t needed_ctx = std::max(options_.context_limit, static_cast<int32_t>(prompt_tokens.size()));
  auto state_res = hybrid_model_
                       ? hybrid_model_->create_state(needed_ctx)
                       : SequenceState::create_kv(config_, needed_ctx, options_.kv_quant);
  if (!state_res) return state_res.status();
  SequenceState state = std::move(state_res.value());
  memory_manager_.record_ram_state(state.total_byte_size());

  if (hybrid_model_) {
    Status st = hybrid_model_->forward_sequence(*backend_, prompt_tokens, state, logits,
                                                scheduler_.get(), cancel_flag, engram_.get());
    if (!st) return st;
    return logits;
  }

  LayerStatsCallback cb = nullptr;
  if (layer_stats_out) {
    layer_stats_out->clear();
    cb = [layer_stats_out](const LayerStats& ls) { layer_stats_out->push_back(ls); };
  }

  Status st = model_.forward_sequence(*backend_, prompt_tokens, state, logits, cancel_flag, cb,
                                      engram_.get());
  if (!st) return st;
  return logits;
}

Result<GenerationResult> InferenceEngine::generate(
    std::span<const int32_t> prompt_tokens, int32_t max_new_tokens, SamplingParams sampling,
    const std::function<void(int32_t, std::string_view)>& on_token,
    const std::atomic<bool>* cancel_flag, TokenConstraint* constraint,
    PromptCacheOptions cache, const bool* stop_requested) {
  const auto t_start = std::chrono::steady_clock::now();
  if (prompt_tokens.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "generate requires non-empty prompt_tokens");
  }
  if (max_new_tokens < 0) {
    return Status::err(ErrorCode::InvalidArgument, "max_new_tokens must be >= 0");
  }

  if (prompt_tokens.size() > static_cast<size_t>(INT32_MAX - std::max(1, max_new_tokens)))
    return Status::err(ErrorCode::BoundsError, "Prompt and generation exceed position range");
  const int32_t total_needed =
      static_cast<int32_t>(prompt_tokens.size()) + std::max(1, max_new_tokens);
  const bool is_hybrid_q35 = config_.is_qwen35_hybrid();
  const bool use_cuda = cuda_runner_ && (!hybrid_model_ || is_hybrid_q35 || config_.is_moe()) &&
                        total_needed <= cuda_runner_->max_seq_len();
  if (!use_cuda && gguf_ && config_.is_moe())
    return Status::err(ErrorCode::BoundsError, "GGUF MoE requires CUDA within context_limit");
  const int32_t ctx_cap = use_cuda ? cuda_runner_->max_seq_len()
                                   : std::max(options_.context_limit, total_needed);

  struct PrefixCacheGuard {
    std::vector<int32_t>& tokens;
    bool committed = false;
    ~PrefixCacheGuard() {
      if (!committed) tokens.clear();
    }
  } cache_guard{kv_tokens_};

  const bool can_reuse_cpu_state =
      !use_cuda && cpu_kv_state_ && cpu_kv_state_->capacity() >= total_needed &&
      cpu_kv_state_->kv_quant() == options_.kv_quant;

  const bool enabled = cache.enabled && options_.enable_prefix_cache && !engram_;
  const bool cache_hybrid = enabled && is_hybrid_q35 &&
                            (use_cuda || (hybrid_model_ && total_needed <= options_.context_limit));
  const bool cache_dense = enabled && !is_hybrid_q35;
  cache.scope.seed = sampling.seed;
  const int32_t resident = use_cuda ? cuda_runner_->seq_len()
      : (cpu_kv_state_ && (cache_hybrid || can_reuse_cpu_state) ? cpu_kv_state_->seq_len() : 0);
  int32_t lcp = reusable_prefix(kv_tokens_, prompt_tokens, resident, logits_position_,
                                is_hybrid_q35, (cache_dense || cache_hybrid) && hybrid_cuda_ == use_cuda,
                                prefix_scope_, cache.scope);
  prefix_scope_ = enabled ? std::move(cache.scope) : PrefixScope{};

  if (engram_) engram_->reset_state();
  SequenceState* active_cpu_state = nullptr;
  if (use_cuda) {
    if (lcp && cache_hybrid) {
      auto restored = cuda_runner_->copy_delta_checkpoint(true);
      if (!restored) return restored;
    }
    if (lcp > 0) cuda_runner_->rollback_kv(lcp);
    else cuda_runner_->reset_kv();
  } else if (cache_hybrid) {
    if (lcp) {
      size_t idx = 0;
      for (size_t i = 0; i < cpu_kv_state_->num_layers(); ++i) {
        if (auto* delta = cpu_kv_state_->delta_layer(i)) *delta = hybrid_delta_[idx++];
      }
      cpu_kv_state_->set_seq_len(lcp);
    } else {
      auto state = hybrid_model_->create_state(ctx_cap);
      if (!state) return state.status();
      cpu_kv_state_ = std::make_unique<SequenceState>(std::move(state.value()));
      memory_manager_.record_ram_state(cpu_kv_state_->total_byte_size());
    }
    active_cpu_state = cpu_kv_state_.get();
  } else {
    if (!can_reuse_cpu_state || is_hybrid_q35) {
      auto state_res = hybrid_model_ ? hybrid_model_->create_state(ctx_cap)
                                     : SequenceState::create_kv(config_, ctx_cap, options_.kv_quant);
      if (!state_res) return state_res.status();
      cpu_kv_state_ = std::make_unique<SequenceState>(std::move(state_res.value()));
      memory_manager_.record_ram_state(cpu_kv_state_->total_byte_size());
      lcp = 0;
    }
    cpu_kv_state_->set_seq_len(lcp);
    active_cpu_state = cpu_kv_state_.get();
  }

  GenerationResult res;
  res.prompt_tokens.assign(prompt_tokens.begin(), prompt_tokens.end());
  res.prefix_cache_hit_tokens = lcp;
  res.device_name = use_cuda ? cuda_backend_->device_info().name : backend_->device_info().name;

  std::vector<float> logits(static_cast<size_t>(config_.vocab_size), 0.0f);
  Sampler sampler(sampling);

  const auto prompt_tail = prompt_tokens.subspan(static_cast<size_t>(lcp));
  Status st;
  if (prompt_tail.empty()) {
    if (cancel_flag && cancel_flag->load()) return Status::err(ErrorCode::Cancelled, "Cancelled");
    logits = prefix_logits_;
  } else if (use_cuda) {
    st = cuda_runner_->forward_sequence(prompt_tail, logits, cancel_flag);
  } else if (hybrid_model_) {
    st = hybrid_model_->forward_sequence(*backend_, prompt_tail, *active_cpu_state, logits,
                                         scheduler_.get(), cancel_flag, engram_.get());
  } else {
    st = model_.forward_sequence(*backend_, prompt_tail, *active_cpu_state, logits, cancel_flag,
                                 nullptr, engram_.get());
  }
  if (!st) return st;
  if (cache_dense && !prompt_tail.empty()) {
    prefix_logits_ = logits;
    logits_position_ = prompt_tokens.size();
  }
  // HTTP advances one checkpoint with the conversation. Direct callers can
  // still pin the first prompt when repeatedly branching from it.
  if (cache_hybrid && (!lcp || (cache.advance_checkpoint && !prompt_tail.empty()))) {
    kv_tokens_.clear();
    hybrid_delta_.clear();
    if (use_cuda) {
      st = cuda_runner_->copy_delta_checkpoint(false);
      if (!st && st.code != ErrorCode::OutOfMemory) return st;
    } else {
      for (size_t i = 0; i < active_cpu_state->num_layers(); ++i) {
        if (auto* delta = active_cpu_state->delta_layer(i)) hybrid_delta_.push_back(*delta);
      }
    }
    if (st) {
      hybrid_cuda_ = use_cuda;
      if (use_cuda) memory_manager_.record_vram_allocation(cuda_runner_->allocated_vram_bytes());
      prefix_logits_ = logits;
      logits_position_ = prompt_tokens.size();
      kv_tokens_ = res.prompt_tokens;
    }
  }
  if (cache_hybrid && !use_cuda) {
    uint64_t bytes = active_cpu_state->total_byte_size();
    for (const auto& delta : hybrid_delta_) bytes += delta.byte_size();
    memory_manager_.record_ram_state(bytes);
  }
  const auto t_prefill_done = std::chrono::steady_clock::now();
  res.prefill_ms =
      std::chrono::duration<double, std::milli>(t_prefill_done - t_start).count();
  res.ttft_ms = res.prefill_ms;
  res.prefill_tok_per_sec =
      res.prefill_ms > 0.0 ? (static_cast<double>(prompt_tail.size()) / (res.prefill_ms / 1000.0)) : 0.0;

  std::vector<int32_t> history(prompt_tokens.begin(), prompt_tokens.end());
  auto out_res = run_decode_loop(
      t_start, std::move(res), std::move(history), std::move(logits), max_new_tokens, /*mrope_delta=*/0,
      ctx_cap, use_cuda, active_cpu_state, sampling, on_token, cancel_flag, constraint, stop_requested);
  if (!out_res) return out_res.status();

  if (cache_dense) {
    const int32_t final_len = use_cuda ? cuda_runner_->seq_len() : active_cpu_state->seq_len();
    std::vector<int32_t> full_hist = out_res.value().prompt_tokens;
    full_hist.insert(full_hist.end(), out_res.value().generated_tokens.begin(),
                     out_res.value().generated_tokens.end());
    const size_t keep = std::min<size_t>(full_hist.size(),
                                         static_cast<size_t>(std::max(0, final_len)));
    full_hist.resize(keep);
    kv_tokens_ = std::move(full_hist);
    hybrid_cuda_ = use_cuda;
  } else if (!cache_hybrid) {
    kv_tokens_.clear();
  }
  cache_guard.committed = true;
  return out_res;
}

Result<GenerationResult> InferenceEngine::generate_multimodal(
    const MultimodalInput& input, int32_t max_new_tokens, SamplingParams sampling,
    const std::function<void(int32_t, std::string_view)>& on_token,
    const std::atomic<bool>* cancel_flag, TokenConstraint* constraint) {
  const auto t_start = std::chrono::steady_clock::now();
  if (input.tokens.empty()) {
    return Status::err(ErrorCode::InvalidArgument, "generate_multimodal requires non-empty tokens");
  }
  if (max_new_tokens < 0) {
    return Status::err(ErrorCode::InvalidArgument, "max_new_tokens must be >= 0");
  }

  const size_t N = input.tokens.size();
  const size_t H = static_cast<size_t>(config_.hidden_size);
  std::vector<int32_t> span_at_tok(N, -1);
  for (size_t si = 0; si < input.images.size(); ++si) {
    const auto& sp = input.images[si];
    if (sp.num_tokens <= 0 || sp.merged_h <= 0 || sp.merged_w <= 0 ||
        sp.merged_h * sp.merged_w != sp.num_tokens ||
        sp.token_offset + static_cast<size_t>(sp.num_tokens) > N ||
        sp.embeddings.size() != static_cast<size_t>(sp.num_tokens) * H) {
      return Status::err(ErrorCode::InvalidArgument, "Invalid MultimodalImageSpan dimensions");
    }
    for (int32_t k = 0; k < sp.num_tokens; ++k) {
      if (span_at_tok[sp.token_offset + static_cast<size_t>(k)] >= 0) {
        return Status::err(ErrorCode::InvalidArgument, "Overlapping MultimodalImageSpan");
      }
      span_at_tok[sp.token_offset + static_cast<size_t>(k)] = static_cast<int32_t>(si);
    }
  }

  const int32_t total_needed = static_cast<int32_t>(N) + std::max(1, max_new_tokens);
  const bool is_hybrid_q35 = config_.is_qwen35_hybrid();
  const bool use_cuda = cuda_runner_ && (!hybrid_model_ || is_hybrid_q35 || config_.is_moe()) &&
                        total_needed <= cuda_runner_->max_seq_len();
  if (!use_cuda && gguf_ && config_.is_moe())
    return Status::err(ErrorCode::BoundsError, "GGUF MoE requires CUDA within context_limit");
  const int32_t ctx_cap = use_cuda ? cuda_runner_->max_seq_len()
                                   : std::max(options_.context_limit, total_needed);

  kv_tokens_.clear();
  if (engram_) engram_->reset_state();
  std::vector<int32_t> mm_hist;
  mm_hist.reserve(N);
  std::unique_ptr<SequenceState> owned_state;
  SequenceState* active_cpu_state = nullptr;
  if (use_cuda) {
    cuda_runner_->reset_kv();
  } else if (hybrid_model_) {
    auto state_res = hybrid_model_->create_state(ctx_cap);
    if (!state_res) return state_res.status();
    owned_state = std::make_unique<SequenceState>(std::move(state_res.value()));
    active_cpu_state = owned_state.get();
    memory_manager_.record_ram_state(active_cpu_state->total_byte_size());
  } else {
    auto state_res = SequenceState::create_kv(config_, ctx_cap, options_.kv_quant);
    if (!state_res) return state_res.status();
    cpu_kv_state_ = std::make_unique<SequenceState>(std::move(state_res.value()));
    active_cpu_state = cpu_kv_state_.get();
    memory_manager_.record_ram_state(active_cpu_state->total_byte_size());
  }

  GenerationResult res;
  res.prompt_tokens = input.tokens;
  res.device_name = use_cuda ? cuda_backend_->device_info().name : backend_->device_info().name;
  std::vector<float> logits(static_cast<size_t>(config_.vocab_size), 0.0f);

  int32_t cur_mrope = 0;
  size_t tok_i = 0;
  while (tok_i < N) {
    const int32_t sidx = span_at_tok[tok_i];
    if (sidx >= 0) {
      const auto& sp = input.images[static_cast<size_t>(sidx)];
      for (int32_t r = 0; r < sp.merged_h; ++r) {
        for (int32_t c = 0; c < sp.merged_w; ++c) {
          const int32_t patch_idx = r * sp.merged_w + c;
          const int32_t kv_pos = static_cast<int32_t>(sp.token_offset) + patch_idx;
          const bool is_last = (static_cast<size_t>(kv_pos) + 1 == N);
          std::span<const float> emb(sp.embeddings.data() + static_cast<size_t>(patch_idx) * H, H);
          const int32_t pt = cur_mrope;
          const int32_t ph = cur_mrope + r;
          const int32_t pw = cur_mrope + c;
          mm_hist.push_back(0);
          Status st;
          if (use_cuda) {
            st = cuda_runner_->forward_embedding(emb, kv_pos, pt, ph, pw, logits, is_last, cancel_flag);
          } else if (hybrid_model_) {
            st = hybrid_model_->forward_embedding(*backend_, emb, kv_pos, pt, ph, pw,
                                                  *active_cpu_state, logits, is_last,
                                                  scheduler_.get(), cancel_flag, engram_.get(),
                                                  mm_hist);
          } else {
            st = model_.forward_embedding(*backend_, emb, kv_pos, *active_cpu_state, logits,
                                          is_last, cancel_flag, nullptr, engram_.get(), mm_hist);
          }
          if (!st) return st;
        }
      }
      cur_mrope += std::max(sp.merged_h, sp.merged_w);
      tok_i += static_cast<size_t>(sp.num_tokens);
    } else {
      const int32_t kv_pos = static_cast<int32_t>(tok_i);
      const bool is_last = (tok_i + 1 == N);
      mm_hist.push_back(input.tokens[tok_i]);
      Status st;
      if (use_cuda) {
        st = cuda_runner_->forward_token_pos(input.tokens[tok_i], kv_pos, cur_mrope, cur_mrope,
                                             cur_mrope, logits, is_last, cancel_flag);
      } else if (hybrid_model_) {
        st = hybrid_model_->forward_token_pos(*backend_, input.tokens[tok_i], kv_pos, cur_mrope,
                                              cur_mrope, cur_mrope, *active_cpu_state, logits,
                                              is_last, scheduler_.get(), cancel_flag, engram_.get(),
                                              mm_hist);
      } else {
        st = model_.forward_token(*backend_, input.tokens[tok_i], kv_pos, *active_cpu_state, logits,
                                  cancel_flag, nullptr, engram_.get(), mm_hist);
      }
      if (!st) return st;
      ++cur_mrope;
      ++tok_i;
    }
  }

  const auto t_prefill_done = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_done - t_start).count();
  res.ttft_ms = res.prefill_ms;
  res.prefill_tok_per_sec =
      res.prefill_ms > 0.0 ? (static_cast<double>(N) / (res.prefill_ms / 1000.0)) : 0.0;

  const int32_t mrope_delta = cur_mrope - static_cast<int32_t>(N);
  std::vector<int32_t> history = input.tokens;
  return run_decode_loop(t_start, std::move(res), std::move(history), std::move(logits), max_new_tokens,
                         mrope_delta, ctx_cap, use_cuda, active_cpu_state, sampling, on_token,
                         cancel_flag, constraint);
}

Result<GenerationResult> InferenceEngine::run_decode_loop(
    std::chrono::steady_clock::time_point t_start, GenerationResult res,
    std::vector<int32_t> history, std::vector<float> logits,
    int32_t max_new_tokens, int32_t mrope_delta, int32_t ctx_cap, bool use_cuda,
    SequenceState* active_cpu_state, SamplingParams sampling,
    const std::function<void(int32_t, std::string_view)>& on_token,
    const std::atomic<bool>* cancel_flag, TokenConstraint* constraint,
    const bool* stop_requested) {
  Sampler sampler(sampling);
  const auto t_decode_start = std::chrono::steady_clock::now();

  auto forward_one = [&](int32_t tok, int32_t kv_pos, std::span<float> out) -> Status {
    const int32_t mp = kv_pos + mrope_delta;
    if (use_cuda) {
      return cuda_runner_->forward_token_pos(tok, kv_pos, mp, mp, mp, out, true, cancel_flag);
    }
    if (hybrid_model_) {
      return hybrid_model_->forward_token_pos(*backend_, tok, kv_pos, mp, mp, mp,
                                              *active_cpu_state, out, true, scheduler_.get(),
                                              cancel_flag, engram_.get(), history);
    }
    return model_.forward_token(*backend_, tok, kv_pos, *active_cpu_state, out, cancel_flag,
                                nullptr, engram_.get(), history);
  };

  auto emit_token = [&](int32_t tok) -> bool {
    if (res.generated_tokens.empty()) {
      const auto t_first = std::chrono::steady_clock::now();
      res.ttft_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
    }
    res.generated_tokens.push_back(tok);
    history.push_back(tok);
    std::string piece;
    if (tokenizer_) {
      int32_t single[1] = {tok};
      auto dec = tokenizer_->decode(single, false);
      if (dec) piece = std::move(dec.value());
    }
    if (on_token) on_token(tok, piece);
    return config_.is_eos(tok) || (stop_requested && *stop_requested);
  };

  int32_t generated_count = 0;
  const bool spec_greedy = (mrope_delta == 0) && options_.enable_speculative &&
                           (!hybrid_model_ || (use_cuda && config_.is_moe())) &&
                           !config_.is_qwen35_hybrid() && !engram_ && constraint == nullptr &&
                           sampling.temperature <= 0.0f && sampling.repeat_penalty == 1.0f;

  while (generated_count < max_new_tokens) {
    if (cancel_flag && cancel_flag->load(std::memory_order_acquire)) {
      return Status::err(ErrorCode::Cancelled, "Generation cancelled");
    }
    const int32_t remaining = max_new_tokens - generated_count;
    const int32_t cur_seq = use_cuda ? cuda_runner_->seq_len() : active_cpu_state->seq_len();

    if (spec_greedy && remaining > 1 && cur_seq + 1 < ctx_cap) {
      const int32_t max_draft =
          std::min({options_.speculative_draft_tokens, remaining - 1, ctx_cap - cur_seq - 1});
      if (max_draft > 0) {
        const bool grouped = use_cuda && config_.is_moe();
        const int32_t limit = grouped ? std::min<int32_t>(max_draft, cuda_runner_->verification_capacity())
                                      : max_draft;
        NgramDrafter drafter(2, 4, limit);
        auto draft = drafter.draft(history);
        if (!draft.empty()) {
          std::vector<std::vector<float>> target_logits;
          target_logits.reserve(draft.size() + 1);
          target_logits.push_back(logits);
          if (grouped) {
            auto st = cuda_runner_->verify_draft(draft, target_logits, res.verification,
                options_.speculative_exact ? 0 : options_.speculative_expert_cap, cancel_flag);
            if (!st) return st;
          } else {
            for (size_t di = 0; di < draft.size(); ++di) {
              auto& row = target_logits.emplace_back(config_.vocab_size);
              Status st = forward_one(draft[di], cur_seq + static_cast<int32_t>(di), row);
              if (!st) return st;
            }
          }

          auto ver = SpeculativeVerifier::verify_greedy(draft, target_logits);
          res.speculative_drafted += draft.size();
          // A matching EOS terminates acceptance even if the draft continues.
          for (size_t i = 0; i < ver.draft_hits; ++i) {
            if (config_.is_eos(draft[i])) {
              ver.draft_hits = i + 1;
              break;
            }
          }
          res.speculative_accepted += ver.draft_hits;

          const int32_t rollback_len = cur_seq + static_cast<int32_t>(ver.draft_hits);
          if (use_cuda) cuda_runner_->rollback_kv(rollback_len);
          else active_cpu_state->set_seq_len(rollback_len);

          bool hit_eos = false;
          for (size_t ai = 0; ai < ver.accepted_tokens.size() && generated_count < max_new_tokens; ++ai) {
            ++generated_count;
            if (emit_token(ver.accepted_tokens[ai])) {
              hit_eos = true;
              break;
            }
          }
          if (hit_eos || generated_count >= max_new_tokens) break;
          Status st = forward_one(ver.accepted_tokens.back(), rollback_len, logits);
          if (!st) return st;
          continue;
        }
      }
    }

    if (constraint != nullptr) {
      constraint->mask_logits(logits, config_.eos_token_ids);
    }
    auto tok_res = sampler.sample(logits, history);
    if (!tok_res) return tok_res.status();
    const int32_t next_tok = tok_res.value();
    ++generated_count;
    if (emit_token(next_tok)) break;
    if (constraint != nullptr) {
      Status cst = constraint->accept_token(next_tok);
      if (!cst) return cst;
      if (constraint->is_closed()) break;
    }

    if (generated_count < max_new_tokens) {
      Status st = forward_one(next_tok, cur_seq, logits);
      if (!st) return st;
    }
  }

  const auto t_decode_end = std::chrono::steady_clock::now();
  res.decode_ms =
      std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();
  res.decode_tok_per_sec =
      (res.decode_ms > 0.0 && !res.generated_tokens.empty())
          ? (static_cast<double>(res.generated_tokens.size()) / (res.decode_ms / 1000.0))
          : 0.0;

  if (tokenizer_ && !res.generated_tokens.empty()) {
    auto dec = tokenizer_->decode(res.generated_tokens, true);
    if (dec) res.generated_text = std::move(dec.value());
  }

  if (use_cuda) memory_manager_.record_vram_allocation(cuda_runner_->allocated_vram_bytes());
  res.memory_stats = memory_manager_.stats();
  if (scheduler_) res.scheduler_telemetry = scheduler_->telemetry();
  res.engram_stats = engram_stats();
  res.moe_streamer_stats = moe_streamer_stats();
  return res;
}

}  // namespace aether
