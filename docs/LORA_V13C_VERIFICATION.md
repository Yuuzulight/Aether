# Aether v1.3c synthetic verification

Local branch `feat/v1.3c-hybrid-moe-lora-sse` starts at
`50e8e62ceec1699a6fec0be35214045d97402be0`. Reproduce on Windows with CUDA available.

```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
$env:CL='/MP1'
cmake --build build --config Release --parallel 2
ctest --test-dir build -C Release -j 1 --output-on-failure
ctest --test-dir build -C Release -j 1 -R 'MixedLayerAdapters|SyntheticQwen35' -V
node --test integrations/mana/test_aether_runtime.js
$env:AETHER_TEST_CUDA='1'
python -m pytest -q -s tests/python/test_full_lora.py tests/python/test_server_api.py
```

Release built successfully. CTest passed 84/84 enabled tests in 15.75 seconds
with zero failures or skips. CudaBackendTest.ProjectionProfile and ProjectionTiming
were disabled. The focused rerun passed 2/2, Node passed 4/4 and pytest passed
16/16 with no skips.

## Logits and replacement budgets

| Fixture | Single targets | Max absolute CPU/CUDA difference | Warm tokens out of 9 | Fixed bytes | First selection including scratch | Accepted peak bytes |
|---|---:|---:|---:|---:|---:|---:|
| Qwen35 GGUF | 13 | 2.38419e-7 | 9 | 47,376 | 832 | 49,040 |
| Mixed MoE and dense safetensors | 12 | 5.96046e-7 | 8 | 1,152,992 | 1,024 | 1,155,040 |

Each target changed prefill and decode logits. The per-device tests compare
three logit rows exactly against uncached execution, warm reuse and restored
baseline. They also compare combined selections and check a scale change
against a newly loaded engine. Successful changes hit zero tokens first.
An absent target, infinite scale and a budget one byte below each peak preserved
the prior selection and warm logits. The peak includes both sets of weights
and two scratch vectors per set. These are runner allocation counters including
the retained recurrent checkpoint or expert slots. They exclude driver overhead.

The dense probe measured 4.172325e-7 maximum CPU/CUDA difference. CPU versus
NumPy weight merges differed by at most 4.7683716e-7 for single adapters and
4.172325e-7 for mixed adapters. The probe observed three baseline graph captures
and launches across two deactivations. Replacement rejected 85,923 bytes,
accepted 85,924 and restored 70,980 after 64 immediate activations.

## Native loopback chat

Each row ran twice, once per device. Each process served all turns and adapter
POSTs for its row. CPU and CUDA returned identical greedy four-token text.

| Target | CPU / CUDA ports | Base | +0.75 | -0.75 | Both +0.75 | Disabled |
|---|---|---|---|---|---|---|
| output | 64617 / 64681 | (((( | BBBB | AAAA | AAAA | (((( |
| blk.0.ffn_down | 56895 / 56955 | (((( | NbNb | bbbb | bbbb | (((( |
| blk.0.ssm_out | 57026 / 57091 | `<_.<` | `,**,` | `*,*,` | `*,*,` | `<_.<` |
| blk.0.ffn_down_shexp | 57161 / 57224 | (((( | NbNb | bbbb | bbbb | (((( |

The Mana client checked SSE role and content frames, one terminal chunk and one
DONE marker, repeat hits, misses after swaps, warm hits after rejected POSTs,
nonstream text, one-token limits, invalid limits, a split three-token stop
and a partial stop at the length boundary. Hybrid reuse hit the entire prompt.
KV reuse hit all but the last prompt token.

Scope is synthetic. Individual routed expert weights, router adaptation, trained
adapters, physical VRAM exhaustion, concurrent stress, full-model execution and
throughput were outside this run. The private CUDA selector was exercised
through the engine scale API. GGUF MoE execution still requires CUDA.
