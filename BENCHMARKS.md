# Aether Benchmarks & Validation

## Policy on Results

1. **Zero fabricated results:** Every number reported in this file comes from an executed command on real hardware, reproducible via scripts in `python/aether_tools/` and `scripts/`.
2. **Strict category separation:**
   - **Theoretical estimates** (roofline bandwidth/capacity math) belong in `RESEARCH.md` / `ARCHITECTURE.md` and are always labeled `[THEORETICAL]`.
   - **Simulated results** (cache trace replays) are labeled `[SIMULATED]`.
   - **Measured hardware results** are recorded below with exact commit, model, parameters, and generic hardware profile.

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

### Phase 1 — CPU Reference Engine Parity & Baseline

*(Pending execution in Step 6 — will be populated exclusively from real local test runs.)*
