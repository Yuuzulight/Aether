"""Compare CUDA projection settings on the same dense GGUF, using fresh CLI processes."""

import argparse
import array
import json
import math
import os
import pathlib
import statistics
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("model")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--cpu", action="store_true", help="also compare CPU forward logits")
    parser.add_argument("--baseline-cli", help="interleave the previous build at b8 and b32")
    args = parser.parse_args()
    modes = [(8, 0), (32, 0), (64, 0), (8, 1)]
    if args.baseline_cli:
        modes = [(8, 0, "old"), (8, 0), (32, 0, "old"), (32, 0), (64, 0), (8, 1)]
    tokens = ",".join(map(str, range(1, 98)))

    def run(mode, command, *extra, device="cuda"):
        env = dict(os.environ, AETHER_CUDA_PREFILL_BATCH=str(mode[0]),
                   AETHER_CUDA_DP4A=str(mode[1]))
        cli = args.baseline_cli if len(mode) > 2 else args.cli
        cmd = [cli, command, "--model", args.model, "--ctx", "256", "--device",
               device, "--tokens", tokens, "--json", *extra]
        return json.loads(subprocess.check_output(cmd, env=env))

    with tempfile.TemporaryDirectory() as tmp:
        def forward(mode, device="cuda"):
            path = pathlib.Path(tmp) / "logits.bin"
            result = run(mode, "forward", "--logits-out", str(path), device=device)
            print(device, mode, "vocab_size", result["vocab_size"])
            data = array.array("f", path.read_bytes())
            path.unlink()
            if not data or len(data) != result["vocab_size"] or not all(map(math.isfinite, data)):
                raise ValueError("Invalid logits")
            return data

        def compare(a, b):
            if len(a) != len(b):
                raise ValueError("Logit count mismatch")
            print("logits", len(a), "byte_equal", a.tobytes() == b.tobytes(),
                  "changed", sum(x != y for x, y in zip(a, b)),
                  "max_abs", max(abs(x - y) for x, y in zip(a, b)))

        baseline = forward(modes[0])
        if args.cpu:
            compare(baseline, forward((8, 0), "cpu"))
        for mode in modes[1:]:
            compare(baseline, forward(mode))

    samples = {mode: [] for mode in modes}
    for i in range(args.rounds):
        start = i % len(modes)
        for mode in modes[start:] + modes[:start]:
            result = run(mode, "generate", "--max-tokens", "32", "--temp", "0", "--seed", "42")
            if not i:
                print(result["device"])
            samples[mode].append(result)
            ids = result["generated_tokens"]
            print(mode, result["prefill_ms"], result["decode_ms"], len(ids),
                  "same_ids", ids == samples[modes[0]][0]["generated_tokens"], flush=True)
    for mode, runs in samples.items():
        print(mode, {key: statistics.median(r[key] for r in runs)
                     for key in ("prefill_ms", "decode_ms", "prefill_tok_per_sec",
                                 "decode_tok_per_sec", "vram_allocated_bytes")})


if __name__ == "__main__":
    main()
