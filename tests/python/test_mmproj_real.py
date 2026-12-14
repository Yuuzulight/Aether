import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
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


def _make_red_square_png(path: Path) -> bytes:
    pil = pytest.importorskip("PIL.Image")
    pil_draw = pytest.importorskip("PIL.ImageDraw")
    img = pil.new("RGB", (256, 256), (255, 255, 255))
    draw = pil_draw.Draw(img)
    draw.rectangle([48, 48, 208, 208], fill=(220, 20, 20))
    img.save(path, format="PNG")
    return path.read_bytes()


def test_mmproj_qwen3vl_cli_and_http_red_square(tmp_path: Path):
    if os.environ.get("AETHER_SKIP_GPU_TESTS", "") == "1":
        pytest.skip("GPU tests skipped via AETHER_SKIP_GPU_TESTS=1")
    model_str = os.environ.get("AETHER_QWEN35_4B_GGUF", "").strip()
    mm_str = os.environ.get("AETHER_QWEN35_4B_MMPROJ", "").strip()
    if not model_str or not mm_str:
        pytest.skip("Set AETHER_QWEN35_4B_GGUF and AETHER_QWEN35_4B_MMPROJ")
    model_path = Path(model_str)
    mm_path = Path(mm_str)
    if not model_path.exists() or not mm_path.exists():
        pytest.skip("Qwen3.5-4B or mmproj GGUF not found")

    cli = _cli_path()
    img_path = tmp_path / "red_square.png"
    png_bytes = _make_red_square_png(img_path)

    cli_proc = subprocess.run(
        [
            str(cli),
            "generate",
            "--model",
            str(model_path),
            "--vision-model",
            str(mm_path),
            "--image",
            str(img_path),
            "--prompt",
            "What shape and color are in this image? Answer in one short sentence.",
            "--ctx",
            "256",
            "--max-tokens",
            "64",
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
    cli_res = json.loads(cli_proc.stdout)
    cli_text = cli_res["generated_text"].lower()
    assert "red" in cli_text and "square" in cli_text, f"Unexpected CLI vision output: {cli_res}"

    # Verify HTTP /v1/chat/completions with base64 data URI
    srv = subprocess.Popen(
        [
            str(cli),
            "serve",
            "--model",
            str(model_path),
            "--vision-model",
            str(mm_path),
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--ctx",
            "256",
            "--device",
            "cuda",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        line = srv.stdout.readline().strip()
        assert line, "Server did not emit listening JSON line"
        info = json.loads(line)
        port = info["port"]

        b64 = base64.b64encode(png_bytes).decode("ascii")
        payload = {
            "model": "qwen3.5-4b",
            "temperature": 0.0,
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {
                            "type": "text",
                            "text": "What shape and color are in this image? Answer in one short sentence.",
                        },
                    ],
                }
            ],
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        msg_text = (body["choices"][0]["message"].get("content") or "").lower()
        assert "red" in msg_text and "square" in msg_text, f"Unexpected HTTP vision output: {body}"
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
