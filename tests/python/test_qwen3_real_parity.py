import json
import os
import pathlib
import subprocess
import tempfile

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from test_pytorch_parity import cosine_sim, find_aether_cli


@pytest.mark.skipif(
    not os.environ.get("AETHER_TEST_QWEN3_DIR"),
    reason="Set AETHER_TEST_QWEN3_DIR to a local Qwen3 Safetensors directory to run real model parity",
)
def test_real_qwen3_logit_and_generation_parity():
    model_dir = pathlib.Path(os.environ["AETHER_TEST_QWEN3_DIR"])
    assert model_dir.is_dir(), f"Missing model dir: {model_dir}"

    cli = find_aether_cli()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16
    ).eval()

    prompt = "The capital of France is"
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

    with torch.no_grad():
        inp = torch.tensor([prompt_ids], dtype=torch.long)
        ref_logits = model(input_ids=inp).logits[0, -1].float().cpu().numpy()
        ref_gen = model.generate(
            inp,
            max_new_tokens=6,
            do_sample=False,
            use_cache=True,
        )[0, len(prompt_ids) :].tolist()

    with tempfile.TemporaryDirectory() as tmp:
        logits_file = pathlib.Path(tmp) / "qwen3_real_logits.f32"
        tokens_arg = ",".join(str(x) for x in prompt_ids)
        extra_dev = ["--device", "cpu"] if os.environ.get("AETHER_SKIP_GPU_TESTS") == "1" else []
        subprocess.run(
            [
                str(cli),
                "forward",
                "--model",
                str(model_dir),
                "--tokens",
                tokens_arg,
                "--logits-out",
                str(logits_file),
                "--ctx",
                "128",
                *extra_dev,
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        aether_logits = np.fromfile(logits_file, dtype=np.float32)
        assert aether_logits.shape == ref_logits.shape
        cos = cosine_sim(aether_logits, ref_logits)
        top1_ref = int(np.argmax(ref_logits))
        top1_aether = int(np.argmax(aether_logits))
        assert cos > 0.9995, f"Real Qwen3 logit cosine={cos}"
        assert top1_aether == top1_ref, f"Top-1 mismatch: aether={top1_aether} vs ref={top1_ref}"

        # Also validate prompt encoding + greedy multi-token generation via Aether's tokenizer
        gen_proc = subprocess.run(
            [
                str(cli),
                "generate",
                "--model",
                str(model_dir),
                "--prompt",
                prompt,
                "--max-tokens",
                "6",
                "--temp",
                "0.0",
                "--ctx",
                "128",
                *extra_dev,
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        gen_json = json.loads(gen_proc.stdout)
        assert gen_json["prompt_tokens"] == prompt_ids
        assert gen_json["generated_tokens"] == ref_gen
