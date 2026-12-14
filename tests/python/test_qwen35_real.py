import json
import os
import subprocess
from pathlib import Path

import pytest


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


@pytest.mark.parametrize(
    "env_var",
    ["AETHER_QWEN35_2B_GGUF", "AETHER_QWEN35_4B_GGUF"],
)
def test_qwen35_hybrid_cpu_and_cuda_greedy_parity(env_var: str):
    model_str = os.environ.get(env_var, "").strip()
    if not model_str:
        pytest.skip(f"Set {env_var} to local qwen35 GGUF checkpoint")
    model_path = Path(model_str)
    if not model_path.exists():
        pytest.skip(f"Model file not found: {model_path}")

    cli = _cli_path()
    cpu_proc = subprocess.run(
        [
            str(cli),
            "generate",
            "--model",
            str(model_path),
            "--prompt",
            "The capital of France is",
            "--ctx",
            "128",
            "--max-tokens",
            "6",
            "--temp",
            "0.0",
            "--device",
            "cpu",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cpu_res = json.loads(cpu_proc.stdout)
    assert cpu_res["generated_text"].lstrip().startswith("Paris")

    if os.environ.get("AETHER_SKIP_GPU_TESTS", "") == "1":
        return

    cuda_proc = subprocess.run(
        [
            str(cli),
            "generate",
            "--model",
            str(model_path),
            "--prompt",
            "The capital of France is",
            "--ctx",
            "128",
            "--max-tokens",
            "6",
            "--temp",
            "0.0",
            "--device",
            "cuda",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cuda_res = json.loads(cuda_proc.stdout)
    assert cuda_res["generated_tokens"] == cpu_res["generated_tokens"]
    assert cuda_res["decode_tok_per_sec"] > 0.0
