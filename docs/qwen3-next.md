# Qwen3-Coder-Next GGUF validation

The [tensor inventory](qwen3-next-tensors.tsv) records all 843 tensor descriptors from the GGUF v3 header of Unsloth Qwen3-Coder-Next-Q4_K_M.gguf (48,528,320,544 bytes). Dimensions are in GGML order, offsets relative to the tensor data area. Type IDs are 0 F32, 12 Q4_K, 13 Q5_K, 14 Q6_K and 39 MXFP4.

The 36 DeltaNet layers contain Q4_K fused BA, Q5_K QKV and Q5_K output. Twelve layers use full attention. All 48 layers use MXFP4 shared gates and up projections, Q6_K shared down, F32 routing, Q4_K routed gates and up projections. Routed down splits evenly between Q4_K and Q6_K.

## Architecture metadata

~~~
general.architecture qwen3next
qwen3next.block_count 48
qwen3next.context_length 262144
qwen3next.embedding_length 2048
qwen3next.feed_forward_length 5120
qwen3next.attention.head_count 16
qwen3next.attention.head_count_kv 2
qwen3next.rope.freq_base 5000000.0
qwen3next.attention.layer_norm_rms_epsilon 9.999999974752427e-07
qwen3next.expert_count 512
qwen3next.expert_used_count 10
qwen3next.attention.key_length 256
qwen3next.attention.value_length 256
qwen3next.expert_feed_forward_length 512
qwen3next.expert_shared_feed_forward_length 512
qwen3next.ssm.conv_kernel 4
qwen3next.ssm.state_size 128
qwen3next.ssm.group_count 16
qwen3next.ssm.time_step_rank 32
qwen3next.ssm.inner_size 4096
qwen3next.full_attention_interval 4
qwen3next.rope.dimension_count 64
~~~

## Reference and coverage

The [Qwen3Next reference](https://github.com/ggml-org/llama.cpp/blob/79513e8fbb9d1d668b5d5f085789576aa077b061/src/models/qwen3next.cpp#L422-L456) groups beta before alpha **within each key head**. With 32 value heads and 16 key heads, each group has two beta rows and two alpha rows. The [attention path](https://github.com/ggml-org/llama.cpp/blob/79513e8fbb9d1d668b5d5f085789576aa077b061/src/models/qwen3next.cpp#L517-L535) repeats each key head twice. Separate alpha and beta tensors retain the existing tiled ordering. The synthetic two-group fixture checks the exact split against row indices 0,1,4,5 and 2,3,6,7, CPU versus CUDA logits within 0.001 and identical greedy tokens.

Each 17-byte MXFP4 block has one scale and 16 packed bytes, low nibbles first. CPU and CUDA identity projections check all codes exactly against independently scaled E2M1 values, including subnormal scales. CPU checks code 255 against [GGML half-scale arithmetic](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-impl.h) including overflow. CUDA dequantizes inside matvec. Prefill uses one matvec per token. No model conversion or expert requantization is needed.

Full GGUF MoE inference here uses CUDA. CPU tests cover individual projections and synthetic hybrid inference. These tests do not establish full checkpoint logit parity with another inference engine.

## Native tool smoke

Windows Release, RTX 5080, original checkpoint, no weight conversion. The server ran on 127.0.0.1 port 57670 with CUDA, context 1024, two threads, VRAM/RAM budgets 11264/512 MiB, no prefix cache and a 4800 MiB hard maximum working set on the server process only. The first model-loaded health response took 3.199 seconds from process launch. Sampled system peaks reached 66.886% physical RAM and 13,824 MiB GPU memory. The monitor used available physical memory and nvidia-smi, with 100 ms between samples and stop thresholds of 76% and 15300 MiB. The server exited in cleanup and the port closed.

Sequential POST requests to /v1/chat/completions used temperature 0, max_tokens 128, tool_choice required and one get_weather function with a required string city. The prompt was "Call get_weather for Singapore now. Use the tool only." Both HTTP 200 responses returned get_weather with `{"city":"Singapore"}` and finish_reason tool_calls. The client checked the SSE completion ID, reconstructed the indexed call ID, name and arguments, and verified the terminal [DONE]. No tool was executed.

| Mode | Completion ID | Call ID | Prompt tokens | Generated | Prompt tok/s | Decode tok/s |
|---|---|---|---:|---:|---:|---:|
| Nonstream | chatcmpl-aether-1797816094 | call_aether_0 | 88 | 12 | 1.47067 | 2.11179 |
| SSE | chatcmpl-aether-1797816160 | call_aether_1 | 88 | 12 | 2.44536 | 3.76833 |

Rates come from server timings. One request per mode, zero prefix hits, SSE second with potentially warmer caches. The samples cannot isolate streaming overhead or establish general tool-selection quality.

## Local checks

Windows Release with CMake --parallel 2 and MSVC /MP1. Serial CTest (-C Release -j 1) passed 97/97 enabled, zero skips, ProjectionProfile and ProjectionTiming disabled. The focused subset (MXFP4, SlabMixed, GroupedFused and SyntheticQwen35) passed 9/9. Live test_server_api.py passed 21/21 with AETHER_TEST_CUDA=1. The Python MoE hybrid and PyTorch parity suites passed 4/4 using tokenizers 0.22.2 from an isolated temporary directory.

An initial incremental binary returned HTTP 500 with nonfinite shared expert outputs. Rebuilding the GGUF reader restored the expected packed bytes. MXFP4RowLayout now asserts that a 32 by 2 tensor maps to 34 bytes and rejects partial rows. Both final requests above used the rebuilt binary without debugging instrumentation.

The separate-projection validation follow-up passed 99/99 enabled Release tests, zero skips and the same two disabled profiles. The expanded focused set passed 11/11 including separate CUDA rejection of rank-three alpha and undersized MXFP4 beta. Live metrics above were measured before this follow-up on the unchanged fused path.
