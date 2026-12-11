import argparse
import json
import pathlib
import subprocess
import sys


def run_benchmark(cli_path: str, model_dir: str, prompt: str, max_tokens: int, ctx: int, threads: int) -> dict:
    cmd = [
        cli_path,
        "generate",
        "--model",
        model_dir,
        "--prompt",
        prompt,
        "--max-tokens",
        str(max_tokens),
        "--temp",
        "0.0",
        "--ctx",
        str(ctx),
        "--threads",
        str(threads),
        "--json",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible Aether CPU baseline benchmark.")
    parser.add_argument("--cli", required=True, help="Path to aether-cli executable")
    parser.add_argument("--model", required=True, help="Path to model directory")
    parser.add_argument("--prompt", default="Explain why modular software architecture matters in three concise sentences.")
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--ctx", type=int, default=256)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    result = run_benchmark(args.cli, args.model, args.prompt, args.max_tokens, args.ctx, args.threads)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
