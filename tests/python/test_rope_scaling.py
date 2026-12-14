import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS


def _cli_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "build" / "Release" / "aether-cli.exe",
        root / "build" / "Release" / "aether-cli",
        root / "build" / "aether-cli",
        root / "build" / "aether-cli.exe",
    ]
    for c in candidates:
        if c.exists():
            return c
    pytest.skip("aether-cli binary not found")


def _run_aether_rope(cfg_dict: dict) -> tuple[np.ndarray, float]:
    cli = _cli_path()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(cfg_dict, f)
        tmp_path = f.name
    try:
        proc = subprocess.run(
            [str(cli), "rope-inv-freq", "--config", tmp_path, "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        return np.array(data["inv_freq"], dtype=np.float64), float(data["mscale"])
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@pytest.mark.parametrize(
    "case_name,rope_scaling,extra_cfg",
    [
        (
            "linear_2x",
            {"rope_type": "linear", "factor": 2.0},
            {"hidden_size": 256, "num_attention_heads": 4, "max_position_embeddings": 4096, "rope_theta": 10000.0},
        ),
        (
            "yarn_4x_default_mscale",
            {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 2048},
            {"hidden_size": 256, "num_attention_heads": 4, "max_position_embeddings": 8192, "rope_theta": 10000.0},
        ),
        (
            "yarn_8x_qwen_mscale",
            {
                "rope_type": "yarn",
                "factor": 8.0,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
            },
            {"hidden_size": 512, "num_attention_heads": 8, "max_position_embeddings": 32768, "rope_theta": 1000000.0},
        ),
        (
            "llama3_8x",
            {
                "rope_type": "llama3",
                "factor": 8.0,
                "original_max_position_embeddings": 8192,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
            },
            {"hidden_size": 512, "num_attention_heads": 8, "max_position_embeddings": 65536, "rope_theta": 500000.0},
        ),
    ],
)
def test_rope_scaling_matches_transformers(case_name: str, rope_scaling: dict, extra_cfg: dict):
    cfg_dict = {
        "architectures": ["LlamaForCausalLM"],
        "vocab_size": 32000,
        "num_hidden_layers": 2,
        "intermediate_size": extra_cfg["hidden_size"] * 2,
        "num_key_value_heads": extra_cfg["num_attention_heads"],
        **extra_cfg,
        "rope_scaling": rope_scaling,
    }
    hf_cfg = LlamaConfig(**extra_cfg, rope_scaling=rope_scaling)
    rope_type = rope_scaling["rope_type"]
    ref_inv, ref_mscale = ROPE_INIT_FUNCTIONS[rope_type](hf_cfg)
    ref_np = ref_inv.detach().cpu().numpy().astype(np.float64)

    got_inv, got_mscale = _run_aether_rope(cfg_dict)
    np.testing.assert_allclose(got_inv, ref_np, rtol=1e-6, atol=1e-9, err_msg=f"Mismatch in {case_name}")
    assert abs(got_mscale - float(ref_mscale)) < 1e-6, f"mscale mismatch in {case_name}: {got_mscale} vs {ref_mscale}"
