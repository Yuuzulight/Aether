import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")


def _quants_dir() -> Path:
    val = os.environ.get("AETHER_QUANTS_DIR", "").strip()
    if not val:
        pytest.skip("Set AETHER_QUANTS_DIR to directory containing quantized GGUF variants")
    p = Path(val)
    if not p.exists():
        pytest.skip(f"AETHER_QUANTS_DIR does not exist: {p}")
    return p


QUANT_TYPES = ["Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K_M", "Q5_K_M", "IQ4_NL", "IQ4_XS"]
TARGET_GGML_NAMES = {
    "Q4_1": "Q4_1",
    "Q5_0": "Q5_0",
    "Q5_1": "Q5_1",
    "Q2_K": "Q2_K",
    "Q3_K_M": "Q3_K",
    "Q5_K_M": "Q5_K",
    "IQ4_NL": "IQ4_NL",
    "IQ4_XS": "IQ4_XS",
}


def _cli_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    for c in [
        root / "build" / "Release" / "aether-cli.exe",
        root / "build" / "Release" / "aether-cli",
        root / "build" / "aether-cli",
    ]:
        if c.exists():
            return c
    pytest.skip("aether-cli binary not found")


@pytest.mark.parametrize("qname", QUANT_TYPES)
def test_gguf_quant_dequant_and_cuda_generation_parity(qname: str):
    if os.environ.get("AETHER_SKIP_GPU_TESTS", "") == "1":
        pytest.skip("GPU tests skipped via AETHER_SKIP_GPU_TESTS=1")
    model_path = _quants_dir() / f"Qwen3-1.7B-{qname}.gguf"
    if not model_path.exists():
        pytest.skip(f"Local quantized GGUF not found: {model_path}")

    cli = _cli_path()
    reader = gguf.GGUFReader(str(model_path), "r")
    want_type = TARGET_GGML_NAMES[qname]
    chosen = None
    for t in reader.tensors:
        if t.tensor_type.name == want_type and len(t.shape) == 2:
            chosen = t
            break
    if chosen is None:
        # Fallback to any blk.0 weight if target mix converted another tensor.
        for t in reader.tensors:
            if t.name.startswith("blk.0.") and len(t.shape) == 2:
                chosen = t
                break
    assert chosen is not None, f"No 2D tensor found in {model_path}"

    # Row-0 reference dequantization via gguf.quants
    cols = int(chosen.shape[0])
    qtype = chosen.tensor_type
    row_blocks = cols // gguf.GGML_QUANT_SIZES[qtype][0]
    row_bytes = row_blocks * gguf.GGML_QUANT_SIZES[qtype][1]
    raw_row0 = np.asarray(chosen.data[0], dtype=np.uint8)[:row_bytes]
    ref_row0 = gguf.quants.dequantize(raw_row0, qtype).astype(np.float32).reshape(-1)

    deq_proc = subprocess.run(
        [str(cli), "dequant-tensor", "--gguf", str(model_path), "--tensor", chosen.name, "--row", "0", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    deq_json = json.loads(deq_proc.stdout)
    got_row0 = np.array(deq_json["values"], dtype=np.float32)
    np.testing.assert_allclose(
        got_row0, ref_row0, rtol=1e-4, atol=1e-5,
        err_msg=f"Row-0 dequant mismatch for {qname} ({chosen.name}, type={want_type})"
    )

    # Greedy generation on CUDA + CPU sanity check
    cuda_proc = subprocess.run(
        [
            str(cli), "generate", "--model", str(model_path),
            "--prompt", "The capital of France is",
            "--ctx", "128", "--max-tokens", "8", "--temp", "0.0",
            "--device", "cuda", "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cuda_res = json.loads(cuda_proc.stdout)
    assert len(cuda_res["generated_tokens"]) == 8
    assert cuda_res["decode_tok_per_sec"] > 0.0

    cpu_proc = subprocess.run(
        [
            str(cli), "generate", "--model", str(model_path),
            "--prompt", "The capital of France is",
            "--ctx", "128", "--max-tokens", "2", "--temp", "0.0",
            "--device", "cpu", "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cpu_res = json.loads(cpu_proc.stdout)
    assert cpu_res["generated_tokens"][:2] == cuda_res["generated_tokens"][:2], (
        f"CPU vs CUDA greedy mismatch for {qname}: "
        f"cpu={cpu_res['generated_tokens'][:2]} cuda={cuda_res['generated_tokens'][:2]}"
    )
    print(
        f"\n[MEASURED M4 {qname}] tensor={chosen.name} max_dequant_err={np.max(np.abs(got_row0 - ref_row0)):.2e} "
        f"cuda_decode_tok_s={cuda_res['decode_tok_per_sec']:.2f} tokens={cuda_res['generated_tokens']}"
    )
