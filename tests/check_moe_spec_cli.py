"""Run after CudaMoeStreamingTest.VerifyDraft with the Release CLI path as argv[1]."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def generate(*flags):
    command = [
        sys.argv[1], "generate", "--device", "cuda", "--model",
        str(Path(tempfile.gettempdir()) / "aether_moe_verify"),
        "--ctx", "640", "--vram-budget-mb", "1", "--tokens", "5,5,5,5,5,5,5,5", "--max-tokens", "12",
        "--temp", "0", "--json", *flags,
    ]
    return json.loads(subprocess.check_output(command, text=True))


serial = generate()
assert serial["verification_batches"] == 0
spec = ["--speculative", "--speculative-draft", "4"]
cap = ["--speculative-expert-cap", "1"]
for flags, expected in [(spec, 0), (spec + cap, 1), (spec + ["--speculative-exact"] + cap, 0)]:
    result = generate(*flags)
    assert result["verification_batches"] > 0 and result["speculative_drafted"] >= 4
    assert result["verification_expert_cap"] == expected
    assert result["verification_h2d_saved_estimate"] == (
        result["verification_serial_h2d_estimate"] - result["verification_h2d"]
    )
    if expected:
        assert result["verification_dropped_experts"] > 0
        assert result["verification_h2d"] <= 2 * result["verification_batches"]
    else:
        assert result["generated_tokens"] == serial["generated_tokens"]
        assert result["verification_dropped_experts"] == 0
    print(flags, result["device"], result["verification_batches"], result["generated_tokens"])
