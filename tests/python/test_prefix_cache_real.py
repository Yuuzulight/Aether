import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_cli() -> Path:
    root = Path(__file__).resolve().parents[2]
    for c in (
        root / "build" / "Release" / "aether-cli.exe",
        root / "build" / "aether-cli",
        root / "build" / "Release" / "aether-cli",
    ):
        if c.exists():
            return c
    pytest.skip("aether-cli binary not built")


def _http_json(url: str, method: str = "GET", body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method=method
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _wait_ready(base: str, proc: subprocess.Popen, timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early ({proc.returncode})")
        try:
            code, body = _http_json(f"{base}/health")
            if code == 200 and body.get("model_loaded"):
                return
        except Exception:
            pass
        time.sleep(0.15)
    raise TimeoutError("Timed out waiting for Aether server")


def _run_two_turn(cli: Path, model_path: str, prefix_cache: bool):
    port = _pick_free_port()
    base = f"http://127.0.0.1:{port}"
    args = [
        str(cli),
        "serve",
        "--model",
        model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        "cuda",
        "--ctx",
        "512",
    ]
    if not prefix_cache:
        args.append("--no-prefix-cache")

    proc = subprocess.Popen(
        args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        _wait_ready(base, proc)
        _, tel = _http_json(f"{base}/aether/telemetry")
        assert tel["prefix_cache_enabled"] is prefix_cache

        turn1_msgs = [
            {
                "role": "system",
                "content": "You are Aether, a concise systems engineering assistant focused on local inference runtimes and memory management.",
            },
            {
                "role": "user",
                "content": "List three core benefits of separating weights across GPU VRAM, system RAM, and NVMe SSD.",
            },
        ]
        _, r1 = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={"messages": turn1_msgs, "max_tokens": 24, "temperature": 0.0},
        )
        assert r1["timings"]["cache_n"] == 0
        assistant_msg = r1["choices"][0]["message"]["content"]

        turn2_msgs = turn1_msgs + [
            {"role": "assistant", "content": assistant_msg},
            {
                "role": "user",
                "content": "Now summarize those three points into one short sentence.",
            },
        ]
        _, r2 = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={"messages": turn2_msgs, "max_tokens": 24, "temperature": 0.0},
        )
        return r1, r2
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_cuda_prefix_cache_parity_and_ttft():
    if os.environ.get("AETHER_SKIP_GPU_TESTS", "") == "1":
        pytest.skip("AETHER_SKIP_GPU_TESTS=1")
    gguf_path = os.environ.get("AETHER_TEST_GGUF_PATH", "")
    if not gguf_path or not Path(gguf_path).exists():
        pytest.skip("AETHER_TEST_GGUF_PATH not set")

    cli = _find_cli()
    _, r2_cached = _run_two_turn(cli, gguf_path, prefix_cache=True)
    _, r2_uncached = _run_two_turn(cli, gguf_path, prefix_cache=False)

    assert r2_cached["timings"]["cache_n"] > 0
    assert r2_uncached["timings"]["cache_n"] == 0
    assert (
        r2_cached["choices"][0]["message"]["content"]
        == r2_uncached["choices"][0]["message"]["content"]
    )
    print(
        f"[MEASURED PREFIX CACHE] prompt_n={r2_cached['timings']['prompt_n']} "
        f"cache_n={r2_cached['timings']['cache_n']} "
        f"ttft_cached_ms={r2_cached['timings']['ttft_ms']:.2f} "
        f"ttft_uncached_ms={r2_uncached['timings']['ttft_ms']:.2f}"
    )
