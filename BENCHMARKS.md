# Aether Benchmarks & Validation

## Policy on Results

1. **Zero fabricated results:** Every number reported in this file comes from an executed command on real hardware, reproducible via scripts in `python/aether_tools/` and `scripts/`.
2. **Strict category separation:**
   - **Theoretical estimates** (roofline bandwidth/capacity math) belong in `RESEARCH.md` / `ARCHITECTURE.md` and are always labeled `[THEORETICAL]`.
   - **Simulated results** (cache trace replays) are labeled `[SIMULATED]`.
   - **Measured hardware results** are recorded below with exact model, parameters, and generic hardware profile.

---

## Target Comparison Baselines

When later phases reach feature parity, Aether will benchmark equivalent weights, context lengths, and sampling settings against:
- `llama.cpp` (`llama-server` / `llama-bench`)
- `LookAtMyQuant` (`lamq`)
- Unquantized PyTorch / `transformers` reference (where hardware memory permits)

---

## Workload Matrix (Full Suite Target)

1. Everyday conversation (short & multi-turn with prefix reuse)
2. Long-document summarization
3. Translation
4. Mathematical reasoning (with reasoning token budget)
5. Coding & patch generation
6. Tool calling & schema adherence
7. Structured JSON outputs
8. Long-context retrieval (16K -> 131K -> 1M target on hybrid models)
9. Mana-specific agent, memory, and co-residency workflows (gaming swap, TTS/STT/Live2D VRAM sharing)

## Metrics Tracked

- Time to first token (TTFT, ms)
- Prompt processing speed (prefill tok/s)
- Generation speed (decode tok/s) & inter-token latency (ms)
- Peak & sustained VRAM usage, System RAM RSS, NVMe SSD read volume
- PCIe transfer volume & expert cache hit rate (Phases 4–5)
- Numerical parity (`max_abs_diff`, `cosine_similarity`, top-k agreement) & intelligence benchmarks

---

## Measured Results

### Phase 1 — CPU Reference Engine Parity & Baseline `[MEASURED]`

- **Hardware & Build Profile:** Windows 11 x86-64 desktop CPU (AMD Ryzen 7 5800X, 8 cores), 32 GB system RAM, MSVC 19.51 Release (`/O2 /arch:AVX2`), CPU reference backend (`CpuBackend`).

#### 1. C++ Unit & Format Suite (`ctest --test-dir build -C Release --output-on-failure`)
- **Result:** 15 / 15 passed in `0.19s` (`test_core`, `test_formats`, `test_cpu_ops`, `test_transformer`, `test_tokenizer`).

#### 2. Numerical Parity vs. PyTorch `transformers` (`torch 2.12.1+cpu`, `transformers 5.12.1`)

| Test Target | Weight DType | Vocab Size | Logit Cosine Sim | Max Abs Diff | Mean Abs Diff | Top-1 Match | Greedy Generation Match |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Synthetic `Qwen3ForCausalLM` (2L, GQA, QK-Norm) | `F32` | 64 | `> 0.99999` | `< 1e-4` | — | Exact | 8 / 8 tokens exact |
| Synthetic `Qwen3ForCausalLM` (2L, GQA, QK-Norm) | `BF16` | 64 | `> 0.9999` | `< 1e-2` | — | Exact | 8 / 8 tokens exact |
| Synthetic `LlamaForCausalLM` (2L, GQA, untied head) | `F32` | 64 | `> 0.99999` | `< 1e-4` | — | Exact | 6 / 6 tokens exact |
| Real `Qwen3-1.7B` (28L, sharded Safetensors) | `BF16` | 151,936 | `0.999978` | `0.139435` | `0.023595` | Exact (`12095`) | 6 / 6 tokens exact (incl. BPE prompt IDs) |

*Note on `BF16` delta:* PyTorch computes intermediate activations in `bfloat16` (7-bit mantissa), whereas Aether's CPU reference accumulates intermediate activations in `float32` (23-bit mantissa) while reading `BF16` weights zero-copy via `mmap`.

#### 3. Real Checkpoint Format Verification
- `Qwen3-1.7B` sharded Safetensors (2 shards, 311 tensors): bounds verification & FIPS 180-4 SHA-256 verification passed.
- `Qwen3-1.7B-BF16.gguf` (GGUF v3): header/bounds inspection and SHA-256 verification passed.
- `Qwen3-1.7B-Q4_K_M.gguf` (GGUF v3, 1,282,439,136 bytes, 34 KV entries, 311 tensors): header/bounds inspection passed.

#### 4. Phase 1 CPU Reference Baseline Speed (`python/aether_tools/benchmark_harness.py`)
- **Model:** `Qwen3-1.7B` (28 layers, BF16, zero-copy `mmap`, `4,063,515,592` mapped bytes)
- **Settings:** `--threads 8 --ctx 256 --max-tokens 16 --temp 0.0` (12 prompt tokens)
- **Measured Performance:**
  - **Prefill:** `2147.80 ms` (`5.59 tok/s`)
  - **TTFT:** `2148.06 ms`
  - **Decode:** `2354.52 ms` (`6.80 tok/s`, ~`147.16 ms/tok`)
  - **KV State Allocation (`--ctx 256`):** `58,720,256` bytes (`56.00 MiB`)
  - **Duplicate Weight Copies in Heap RAM:** `0` bytes
