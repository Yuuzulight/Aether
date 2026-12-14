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
        root / "build" / "Release" / "aether-cli",
        root / "build" / "aether-cli",
    ):
        if c.exists():
            return c
    pytest.skip("aether-cli binary not found")


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_health(base_url: str, proc: subprocess.Popen):
    deadline = time.time() + 45.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("Timed out waiting for aether-cli serve /health")


def test_cuda_constrained_json_schema_tool_calls_and_overhead():
    if os.environ.get("AETHER_SKIP_GPU_TESTS", "") == "1":
        pytest.skip("GPU tests skipped via AETHER_SKIP_GPU_TESTS=1")
    gguf_path = os.environ.get("AETHER_TEST_GGUF_PATH", "").strip()
    if not gguf_path or not Path(gguf_path).exists():
        pytest.skip("Set AETHER_TEST_GGUF_PATH to Qwen3 GGUF for real constrained CUDA test")

    cli = _find_cli()
    port = _pick_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(cli), "serve",
            "--model", gguf_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--device", "cuda",
            "--ctx", "512",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        _wait_health(base_url, proc)

        # 1. Baseline unconstrained decode timing for latency overhead comparison
        base_resp = _post_json(base_url + "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Write JSON for France with capital Paris."}],
            "max_tokens": 24,
            "temperature": 0.0,
        })
        base_timings = base_resp["timings"]
        base_ms_per_tok = base_timings["predicted_ms"] / max(1, base_timings["predicted_n"])

        # 2. response_format = json_object
        obj_resp = _post_json(base_url + "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Return JSON with country France and capital Paris."}],
            "response_format": {"type": "json_object"},
            "max_tokens": 32,
            "temperature": 0.0,
        })
        obj_parsed = json.loads(obj_resp["choices"][0]["message"]["content"])
        assert isinstance(obj_parsed, dict)
        assert obj_resp.get("json_valid") is True

        # 3. response_format = json_schema
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
                "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "days", "units"],
            "additionalProperties": False,
        }
        sch_resp = _post_json(base_url + "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Give 3-day celsius forecast for Tokyo."}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "forecast", "schema": schema}},
            "max_tokens": 48,
            "temperature": 0.0,
        })
        sch_parsed = json.loads(sch_resp["choices"][0]["message"]["content"])
        assert set(sch_parsed.keys()) >= {"city", "days", "units"}
        assert isinstance(sch_parsed["city"], str)
        assert isinstance(sch_parsed["days"], int)
        assert sch_parsed["units"] in ("celsius", "fahrenheit")
        sch_timings = sch_resp["timings"]
        sch_ms_per_tok = sch_timings["predicted_ms"] / max(1, sch_timings["predicted_n"])
        overhead_ms_per_tok = max(0.0, sch_ms_per_tok - base_ms_per_tok)

        # 4. Required tool_choice -> tool_calls populated cleanly
        tool_resp = _post_json(base_url + "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Check current weather in Osaka in celsius."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city"],
                        "additionalProperties": False,
                    },
                },
            }],
            "tool_choice": "required",
            "max_tokens": 48,
            "temperature": 0.0,
        })
        choice = tool_resp["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        tcs = choice["message"]["tool_calls"]
        assert len(tcs) >= 1
        assert tcs[0]["function"]["name"] == "get_weather"
        args = json.loads(tcs[0]["function"]["arguments"])
        assert isinstance(args["city"], str)

        print(
            f"\n[MEASURED M5 CONSTRAINT] base_ms_tok={base_ms_per_tok:.2f} "
            f"schema_ms_tok={sch_ms_per_tok:.2f} overhead_ms_tok={overhead_ms_per_tok:.2f} "
            f"schema_out={sch_parsed} tool_args={args}"
        )
        assert overhead_ms_per_tok <= 30.0, (
            f"Constrained decoding overhead {overhead_ms_per_tok:.2f} ms/tok exceeded 30 ms/tok limit"
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
