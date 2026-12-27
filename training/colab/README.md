# Aether importance quantization in Colab

Upload [the notebook](aether_imatrix_quantizer.ipynb) into a fresh Google Colab Python runtime with an A100 or L4, CUDA toolkit, CMake, Git and PyTorch. Review the code before granting Drive access. Set a unique `RUN`, select presets and use **Run all**. Existing run directories fail closed. After a failure, inspect partial files and choose another name.

- Leave `INPUT_GGUF` empty for public HF safetensors. Defaults use [Qwen3-0.6B at the pinned revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) ([Apache 2.0](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/LICENSE)). Use a full commit for replacements. No account token required.
- Alternatively set `INPUT_GGUF` to e.g. `/content/drive/MyDrive/Models/qwen3-f16.gguf`. Use one trusted unsplit dense Qwen3 floating model with standard geometry. Check rights and capacity before using a different checkpoint. No requantization, MoE, multimodal or Qwen3.5 support in this workflow.
- Look in `MyDrive/Aether/<RUN>/` for `base.gguf`, `calibration.imatrix`, each selected preset's GGUF and final `results.json`. Keep the matrix with its exact base. Results contain the source identifier, revision for HF, tensor ID counts and perplexities. Keep Drive private.

## Source verification at Aether 93dd7732

| Preset | Allowed packed tensors | Required |
|---|---|---|
| Q4_K_M | Q4_K, Q5_K, Q6_K | Q4_K |
| Q5_K_M | Q5_K, Q6_K | Q5_K |
| Q6_K | Q6_K | Q6_K |

All allow residual F32/F16/BF16 (0/1/30). The notebook checks every tensor before export. A fallback outside the table stops the run. The [enum](../../include/aether/format/gguf.hpp) and [layouts](../../src/format/gguf.cpp) give IDs 12/13/14 and 144/176/210 bytes per 256 weights. [Dense loading](../../src/model/transformer.cpp) preserves these IDs for [CPU decoding](../../src/quant/formats.cpp). [CUDA matvec](../../src/backend/cuda_backend.cpp#L353) dispatches all three, with four-byte alignment required for Q5_K. This establishes source support only. Kernel selection, end-to-end model compatibility and output accuracy remain unverified.

The external build uses [llama.cpp b6000](https://github.com/ggml-org/llama.cpp/tree/4762ad7316dcdec20016ab5985fb46a27902204d) ([MIT](https://github.com/ggml-org/llama.cpp/blob/b6000/LICENSE)). Review the [converter](https://github.com/ggml-org/llama.cpp/blob/b6000/convert_hf_to_gguf.py), [arguments](https://github.com/ggml-org/llama.cpp/blob/b6000/common/arg.cpp), [matrix writer](https://github.com/ggml-org/llama.cpp/blob/b6000/tools/imatrix/imatrix.cpp#L497), [quantizer](https://github.com/ggml-org/llama.cpp/blob/b6000/tools/quantize/quantize.cpp), [mix selection](https://github.com/ggml-org/llama.cpp/blob/b6000/src/llama-quant.cpp) and [perplexity output](https://github.com/ggml-org/llama.cpp/blob/b6000/tools/perplexity/perplexity.cpp#L651). The writer selects GGUF by suffix, so the notebook renames the exported copy only. Preserve applicable licenses and notices when redistributing.

Calibration uses generated Python, JSON calls, patches and prose without reading personal files. Compare each preset to base within each held-out category, using up to six 512-token chunks per category. Lower perplexity means better next-token prediction on these synthetic samples. This does not measure code execution, tool success or the isolated benefit of calibration.

## Planning and local use

For the default small model and two outputs, budget roughly 20–60 minutes on A100 or 25–75 minutes on L4, 12 GB local scratch and 3 GB Drive. These are unmeasured planning estimates allowing tens of minutes for a cold dual-architecture build, downloads and CPU quantization. Host speed and Drive throughput may dominate. Larger models require separate sizing. Colab images and transitive dependencies can change. No GPU probe, build, cloud job, real conversion, timing, perplexity or Windows inference was run for this handoff.

From the Aether repository root in Windows PowerShell with Visual Studio 2022 C++ tools and CMake, download the default Q4_K_M file to `$HOME\Downloads\Q4_K_M.gguf` and run

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DAETHER_BUILD_CLI=ON
cmake --build build --config Release --target aether-cli --parallel 2
.\build\Release\aether-cli.exe generate --model "$HOME\Downloads\Q4_K_M.gguf" --prompt "Write a Python sort function" --max-tokens 64 --temp 0.0 --ctx 2048 --device cuda
```

For serial offline validation with Python and nbformat installed, run `python -B training/colab/test_colab.py -v`. The export test uses simulated tools and temporary files.
