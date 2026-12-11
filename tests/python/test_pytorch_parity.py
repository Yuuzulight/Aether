import json
import os
import pathlib
import subprocess
import tempfile

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM


def find_aether_cli() -> pathlib.Path:
    env_cli = os.environ.get("AETHER_CLI_PATH")
    if env_cli and pathlib.Path(env_cli).exists():
        return pathlib.Path(env_cli)
    root = pathlib.Path(__file__).resolve().parents[2]
    candidates = [
        root / "build" / "Release" / "aether-cli.exe",
        root / "build" / "aether-cli.exe",
        root / "build" / "Debug" / "aether-cli.exe",
        root / "build" / "aether-cli",
        root / "build" / "Release" / "aether-cli",
    ]
    for c in candidates:
        if c.exists():
            return c
    pytest.fail("aether-cli binary not found; build Aether before running parity tests")


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


@pytest.mark.parametrize(
    "dtype,max_diff_tol,cos_tol",
    [(torch.float32, 1e-4, 0.99999), (torch.bfloat16, 1e-2, 0.9999)],
)
def test_qwen3_synthetic_parity(dtype, max_diff_tol, cos_tol):
    torch.manual_seed(1234)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).to(dtype=dtype).eval()

    prompt_ids = [1, 5, 12, 7, 3]
    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        ref_out = model(input_ids=inp)
        ref_logits = ref_out.logits[0, -1].float().cpu().numpy()
        ref_gen = model.generate(
            inp,
            max_new_tokens=8,
            do_sample=False,
            use_cache=True,
        )[0, len(prompt_ids) :].tolist()

    cli = find_aether_cli()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        model.save_pretrained(tmp_dir, safe_serialization=True)
        logits_file = tmp_dir / "logits.f32"
        tokens_arg = ",".join(str(x) for x in prompt_ids)

        subprocess.run(
            [
                str(cli),
                "forward",
                "--model",
                str(tmp_dir),
                "--tokens",
                tokens_arg,
                "--logits-out",
                str(logits_file),
                "--ctx",
                "64",
                "--threads",
                "2",
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        aether_logits = np.fromfile(logits_file, dtype=np.float32)
        assert aether_logits.shape == ref_logits.shape
        max_diff = float(np.max(np.abs(aether_logits - ref_logits)))
        cos = cosine_sim(aether_logits, ref_logits)
        assert max_diff < max_diff_tol, f"max_diff={max_diff} exceeded {max_diff_tol}"
        assert cos > cos_tol, f"cosine={cos} below {cos_tol}"
        assert int(np.argmax(aether_logits)) == int(np.argmax(ref_logits))

        gen_proc = subprocess.run(
            [
                str(cli),
                "generate",
                "--model",
                str(tmp_dir),
                "--tokens",
                tokens_arg,
                "--max-tokens",
                "8",
                "--temp",
                "0.0",
                "--ctx",
                "64",
                "--threads",
                "2",
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        gen_json = json.loads(gen_proc.stdout)
        assert gen_json["generated_tokens"] == ref_gen


def test_llama_untied_head_parity():
    torch.manual_seed(5678)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).to(dtype=torch.float32).eval()
    prompt_ids = [2, 9, 14, 4]

    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        ref_logits = model(input_ids=inp).logits[0, -1].float().cpu().numpy()
        ref_gen = model.generate(inp, max_new_tokens=6, do_sample=False, use_cache=True)[
            0, len(prompt_ids) :
        ].tolist()

    cli = find_aether_cli()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        model.save_pretrained(tmp_dir, safe_serialization=True)
        logits_file = tmp_dir / "logits.f32"
        tokens_arg = ",".join(str(x) for x in prompt_ids)

        subprocess.run(
            [
                str(cli),
                "forward",
                "--model",
                str(tmp_dir),
                "--tokens",
                tokens_arg,
                "--logits-out",
                str(logits_file),
                "--ctx",
                "64",
                "--threads",
                "2",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        aether_logits = np.fromfile(logits_file, dtype=np.float32)
        max_diff = float(np.max(np.abs(aether_logits - ref_logits)))
        cos = cosine_sim(aether_logits, ref_logits)
        assert max_diff < 1e-4
        assert cos > 0.99999

        gen_proc = subprocess.run(
            [
                str(cli),
                "generate",
                "--model",
                str(tmp_dir),
                "--tokens",
                tokens_arg,
                "--max-tokens",
                "6",
                "--temp",
                "0.0",
                "--ctx",
                "64",
                "--threads",
                "2",
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert json.loads(gen_proc.stdout)["generated_tokens"] == ref_gen
