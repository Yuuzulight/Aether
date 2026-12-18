# Aether v1.3b verification for Nova

Base commit `3a5be7d72dc3e3627595c273a873ada498eb39cb` on local branch
`feat/v1.3b-full-layer-lora`. Windows Release on RTX 5080 with serial tests.
The initial incremental build caught a stale three-argument loader call during
editing (C2660). Updating the call to pass ModelConfig resolved it.

## Reproduction in PowerShell

```powershell
cmake -S . -B build
$env:CL='/MP1'
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release -j 1 --output-on-failure
build/Release/test_cuda_backend.exe
node --test integrations/mana/test_aether_runtime.js
$env:AETHER_TEST_CUDA='1'
python -m pytest -q -s tests/python/test_full_lora.py tests/python/test_server_api.py --tb=short
```

CTest passed 83 of 83 enabled tests in 13.56 s with zero failures or skips.
The existing CudaBackendTest.ProjectionProfile and ProjectionTiming remain
disabled. Focused CUDA passed 4/4, Node passed 4/4 and pytest passed 12/12
with zero skips. The pytest suite runs the native lora_probe separately from CTest.

## Numerical evidence

The deterministic single-layer F32 fixture uses 16 hidden units, two query
heads, one KV head, 32 intermediate units and 264 logits. Every single-target
adapter changed prefill logits independently. The probe also tested all eight
targets together, two overlapping adapters at -0.5 and 1.25, ranks 2 and 3,
and alpha 4 and 0. NumPy merged B @ A into base weights independently.
The largest absolute CPU logit errors against merged weights were 4.7683716e-7
(single adapter) and 4.172325e-7 (mixed). CUDA differed from CPU by at most
4.172325e-7 across four-token prefill and one-token decode. Invalid count
preserved active logits byte for byte. Two deactivations restored all baseline
bits. CUDA recorded one capture and three baseline graph launches. Invalid layer,
orientation, rank, missing pair and negative alpha were rejected.

## Native localhost evidence

Mana AetherServerRuntime used authenticated GET and POST against isolated
native processes. Each row shows greedy four-token output after each selection.
The second adapter has -2 times the first B matrix. Successful changes reported
zero cached prefix tokens. Invalid IDs, overflow and malformed requests left the
active selection intact.

| Target | CPU / CUDA ports | Baseline | +0.75 | -0.75 | Both +0.75 | Disabled |
|---|---|---|---|---|---|---|
| output | 51201 / 51242 | (((( | BBBB | AAAA | AAAA | (((( |
| blk.0.ffn_down | 51287 / 51327 | (((( | NbNb | bbbb | bbbb | (((( |

These are synthetic fixtures with printable output weights for the transcript.
No trained adapter, real-model qualification, hybrid or MoE adapter parity,
VRAM exhaustion injection, concurrent load stress or throughput claim is included.
The standalone real-model Qwen3 and Qwen3.5 binaries were built only.
Active CUDA execution stages replacement weights alongside the old selection
and uses eager per-row matvecs. Expert and recurrent matrices are outside scope.
