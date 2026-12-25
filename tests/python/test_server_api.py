import base64
import json
import os
import re
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_cli() -> Path:
    root = Path(__file__).resolve().parents[2]
    candidates = [
        root / "build" / "Release" / "aether-cli.exe",
        root / "build" / "aether-cli",
        root / "build" / "Release" / "aether-cli",
    ]
    for c in candidates:
        if c.exists():
            return c
    pytest.skip("aether-cli binary not built")


def _write_mini_model(model_dir: Path, updates=None, *, printable=False, kv_heads=2, moe=False, pieces=()) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    vocab = 264
    hidden = 16
    inter = 32
    heads = 2
    head_dim = 8

    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    base_vocab = {chr(c): idx for idx, c in enumerate(cs)}
    base_vocab["<|im_start|>"] = 256
    base_vocab["<|im_end|>"] = 257
    base_vocab["<|endoftext|>"] = 258
    base_vocab["he"] = 259
    base_vocab["llo"] = 260
    base_vocab["hello"] = 261
    # Script byte-level token transitions for live framing tests. Reuse the
    # native byte ID for singletons and reserve new IDs for multi-byte pieces.
    byte_symbols = dict(zip(bs, map(chr, cs)))
    script = []
    for piece in pieces:
        symbol = "".join(byte_symbols[b] for b in piece)
        script.append(base_vocab.setdefault(symbol, len(base_vocab)))
    vocab = max(vocab, len(base_vocab))

    config = {
        "model_type": "qwen3",
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": 1,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "max_position_embeddings": 128,
        "tie_word_embeddings": True,
        "eos_token_id": 258,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")

    tokenizer = {
        "model": {"type": "BPE", "vocab": base_vocab, "merges": ["h e", "he llo"]},
        "added_tokens": [
            {"id": 256, "content": "<|im_start|>", "special": True},
            {"id": 257, "content": "<|im_end|>", "special": True},
            {"id": 258, "content": "<|endoftext|>", "special": True},
        ],
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")

    tensors = {
        "model.embed_tokens.weight": (rng.normal(0, 0.1, (vocab, hidden))).astype(np.float32),
        "model.layers.0.input_layernorm.weight": np.ones((hidden,), dtype=np.float32),
        "model.layers.0.post_attention_layernorm.weight": np.ones((hidden,), dtype=np.float32),
        "model.layers.0.self_attn.q_proj.weight": (rng.normal(0, 0.1, (heads * head_dim, hidden))).astype(np.float32),
        "model.layers.0.self_attn.k_proj.weight": (rng.normal(0, 0.1, (kv_heads * head_dim, hidden))).astype(np.float32),
        "model.layers.0.self_attn.v_proj.weight": (rng.normal(0, 0.1, (kv_heads * head_dim, hidden))).astype(np.float32),
        "model.layers.0.self_attn.o_proj.weight": (rng.normal(0, 0.1, (hidden, heads * head_dim))).astype(np.float32),
        "model.layers.0.self_attn.q_norm.weight": np.ones((head_dim,), dtype=np.float32),
        "model.layers.0.self_attn.k_norm.weight": np.ones((head_dim,), dtype=np.float32),
        "model.layers.0.mlp.gate_proj.weight": (rng.normal(0, 0.1, (inter, hidden))).astype(np.float32),
        "model.layers.0.mlp.up_proj.weight": (rng.normal(0, 0.1, (inter, hidden))).astype(np.float32),
        "model.layers.0.mlp.down_proj.weight": (rng.normal(0, 0.1, (hidden, inter))).astype(np.float32),
        "model.norm.weight": np.ones((hidden,), dtype=np.float32),
    }

    if updates is not None or printable or pieces:
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].copy()
        config["tie_word_embeddings"] = False
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        if printable:
            # Restrict greedy fixture output to visible ASCII for the live transcript.
            tensors["lm_head.weight"][94:] = 0
        for name, delta in (updates or {}).items():
            tensors[name] += delta

    if pieces:
        # Zero attention and MLP so the last prompt newline and each following
        # token select their successor through the residual and untied head.
        for value in tensors.values():
            if value.ndim == 2:
                value.fill(0)
        sequence = [base_vocab[byte_symbols[10]], *script, config["eos_token_id"]]
        assert len(set(sequence)) == len(sequence) <= hidden + 1
        for col, (current, following) in enumerate(zip(sequence, sequence[1:])):
            tensors["model.embed_tokens.weight"][current, col] = 1
            tensors["lm_head.weight"][following, col] = 1

    if moe:
        config.update(model_type="qwen3_moe", num_local_experts=2, num_experts_per_tok=1,
                      moe_intermediate_size=inter)
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
        prefix = "model.layers.0.mlp."
        tensors[prefix + "gate.weight"] = rng.normal(0, 0.1, (2, hidden)).astype("<f4")
        for proj in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
            original = tensors.pop(prefix + proj)
            tensors[prefix + "shared_expert." + proj] = original
            for i in range(2):
                tensors[prefix + f"experts.{i}." + proj] = original * 0.5

    header = {}
    offset = 0
    raw_chunks = []
    for name, arr in tensors.items():
        b = arr.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        offset += len(b)
        raw_chunks.append(b)
    header_bytes = json.dumps(header).encode("utf-8")
    with open(model_dir / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for c in raw_chunks:
            f.write(c)


def _write_hybrid_gguf(model: Path) -> Path:
    """Two tiny layers, a byte tokenizer and a printable output head."""
    tokens = list(json.loads((model / "tokenizer.json").read_text())["model"]["vocab"])
    tokens.extend(["<unused1>", "<unused2>"])
    rng = np.random.default_rng(13)

    def string(s):
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw

    props = {"block_count": 2, "embedding_length": 16, "feed_forward_length": 32,
             "attention.head_count": 2, "attention.head_count_kv": 1,
             "attention.key_length": 8, "rope.dimension_count": 4, "full_attention_interval": 2,
             "ssm.conv_kernel": 4, "ssm.state_size": 8, "ssm.group_count": 2,
             "ssm.time_step_rank": 4, "ssm.inner_size": 32}
    meta = string("general.architecture") + struct.pack("<I", 8) + string("qwen35")
    meta += string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens))
    meta += b"".join(map(string, tokens))
    for key, value in props.items():
        meta += string("qwen35." + key) + struct.pack("<II", 4, value)
    shapes = {"token_embd": (264, 16), "output": (264, 16), "output_norm": (16,),
              "blk.0.attn_qkv": (64, 16), "blk.0.attn_gate": (32, 16),
              "blk.0.ssm_alpha": (4, 16), "blk.0.ssm_beta": (4, 16),
              "blk.0.ssm_conv1d": (64, 4), "blk.0.ssm_norm": (8,), "blk.0.ssm_out": (16, 32),
              "blk.0.ssm_a": (4,), "blk.0.ssm_dt.bias": (4,),
              "blk.1.attn_q": (32, 16), "blk.1.attn_k": (8, 16), "blk.1.attn_v": (8, 16),
              "blk.1.attn_output": (16, 16)}
    for layer in (0, 1):
        for name, shape in {"attn_norm": (16,), "post_attention_norm": (16,),
                            "ffn_gate": (32, 16), "ffn_up": (32, 16), "ffn_down": (16, 32)}.items():
            shapes[f"blk.{layer}.{name}"] = shape
    header = b"GGUF" + struct.pack("<IQQ", 3, len(shapes), len(props) + 2) + meta
    data = bytearray()
    for name, shape in shapes.items():
        weights = rng.normal(0, 0.1, shape).astype("<f4")
        if name == "output":
            weights[94:] = 0
        if name.endswith("norm"):
            weights[:] = 1
        if name.endswith("ssm_a"):
            weights[:] = -0.2
        else:
            if not name.endswith(".bias"):
                name += ".weight"
        header += string(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape) + "IQ", *shape[::-1], 0, len(data))
        data.extend(weights.tobytes())
        data.extend(bytes(-len(data) % 32))
    path = model / "hybrid.gguf"
    path.write_bytes(header + bytes(-len(header) % 32) + data)
    return path


def _http_json(url: str, method: str = "GET", body=None, headers=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _wait_ready(base_url: str, proc: subprocess.Popen, timeout: float = 15.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely with code {proc.returncode}")
        try:
            code, body = _http_json(f"{base_url}/health")
            if code == 200 and body.get("status") == "ok":
                return body
        except Exception:
            pass
        time.sleep(0.1)
    raise TimeoutError("Timed out waiting for Aether server")


def _stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
        raise


def _strict_sse(url, body, headers):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={**headers, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        assert response.headers.get_content_type() == "text/event-stream"
        frames = response.read().split(b"\n\n")
    assert frames[-2:] == [b"data: [DONE]", b""]
    events = []
    for frame in frames[:-2]:
        assert frame.startswith(b"data: ") and b"\n" not in frame
        events.append(json.loads(frame[6:].decode("utf-8", errors="strict")))
    assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert all(e["choices"][0]["finish_reason"] is None for e in events[:-1])
    assert events[-1]["choices"][0]["delta"] == {}
    return events


@pytest.mark.parametrize("pieces,limit,stops,content,reasoning,finish", [
    ([b"A\xe2", b"\x82", b"\xac"], 2, [], "A\ufffd", "", "length"),
    ([b"B\xf0\x9f"], 4, [], "B\ufffd", "", "stop"),
    ([b"A\xe2", b"\x82", b"\xac"], 4, [], "A\u20ac", "", "stop"),
    ([b"left<th", b"ink>secret</th", b"ink>right"], 5,
     ["<think>X", "</think>Y"], "leftright", "secret", "stop"),
    ([b"before<think>hidden</think>after"], 1, [], "beforeafter", "hidden", "length"),
    ([b"<th", b"ink>private<", b"/think>okST", b"OPmore"], 6,
     ["<think>other", "</think>other", "STOP"], "ok", "private", "stop"),
    ([b"<think>hidden</thi", b"nk>public"], 3, ["</think>"], "", "hidden", "stop"),
])
def test_sse_bytes_and_reasoning(tmp_path, pieces, limit, stops, content, reasoning, finish):
    model = tmp_path / "scripted"
    _write_mini_model(model, pieces=pieces)
    port = _pick_free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([str(_find_cli()), "serve", "--model", str(model), "--device", "cpu",
                             "--host", "127.0.0.1", "--ctx", "128", "--port", str(port)])
    try:
        _wait_ready(base, proc)
        url = base + "/v1/chat/completions"
        body = {"messages": [{"role": "user", "content": "hello"}],
                "temperature": 0, "max_tokens": limit, "stop": stops}
        events = _strict_sse(url, dict(body, stream=True), {})
        assert events[-1]["choices"][0]["finish_reason"] == finish
        deltas = [event["choices"][0]["delta"] for event in events]
        _, plain = _http_json(url, "POST", body)
        for field, expected in (("content", content), ("reasoning_content", reasoning)):
            assert "".join(d.get(field, "") for d in deltas) == expected
            assert plain["choices"][0]["message"].get(field, "") == expected
    finally:
        _stop_server(proc)


def test_refuses_non_loopback_without_api_key(tmp_path: Path):
    cli = _find_cli()
    port = _pick_free_port()
    res = subprocess.run(
        [str(cli), "serve", "--host", "0.0.0.0", "--port", str(port)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode != 0
    assert "non-loopback" in (res.stderr + res.stdout).lower()


def test_http_server_endpoints_streaming_auth_and_lifecycle(tmp_path: Path):
    cli = _find_cli()
    models_root = tmp_path / "models"
    m1 = models_root / "mini-qwen"
    m2 = models_root / "mini-qwen-2"
    _write_mini_model(m1)
    _write_mini_model(m2, printable=True)

    port = _pick_free_port()
    api_key = "test-secret-key-123"
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            str(cli), "serve",
            "--model", str(m1),
            "--models-dir", str(models_root),
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key", api_key,
            "--device", "cpu",
            "--ctx", "512",  # Includes the serialized tool schema.
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        health = _wait_ready(base, proc)
        assert health["model_loaded"] is True
        assert health["model"] == "mini-qwen"

        # Protected endpoint without token must return 401
        with pytest.raises(urllib.error.HTTPError) as exc:
            _http_json(f"{base}/v1/models")
        assert exc.value.code == 401

        auth = {"Authorization": f"Bearer {api_key}"}

        # /props (including model_path for Mana adoption), /lora-adapters, /v1/models, /tokenize
        _, props = _http_json(f"{base}/props", headers=auth)
        assert props["default_generation_settings"]["n_ctx"] == 512
        assert "mini-qwen" in props["model_path"]
        assert props["vision_loaded"] is False

        _, loras = _http_json(f"{base}/lora-adapters", headers=auth)
        assert loras == []

        _, listed = _http_json(f"{base}/v1/models", headers=auth)
        ids = {m["id"] for m in listed["data"]}
        assert "mini-qwen" in ids and "mini-qwen-2" in ids

        _, tok_res = _http_json(f"{base}/tokenize", method="POST", body={"content": "hello"}, headers=auth)
        assert len(tok_res["tokens"]) >= 1

        # Non-streaming chat completion with timings
        _, chat_res = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={
                "model": "mini-qwen",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "temperature": 0.0,
            },
            headers=auth,
        )
        assert chat_res["object"] == "chat.completion"
        assert chat_res["usage"]["completion_tokens"] >= 1
        assert "predicted_per_second" in chat_res["timings"]
        assert chat_res["timings"]["cache_n"] == 0

        # Second turn extending previous prompt must hit prefix cache
        _, chat_res2 = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={
                "model": "mini-qwen",
                "messages": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": chat_res["choices"][0]["message"]["content"]},
                    {"role": "user", "content": "hello"},
                ],
                "max_tokens": 4,
                "temperature": 0.0,
            },
            headers=auth,
        )
        assert chat_res2["timings"]["cache_n"] > 0

        url = base + "/v1/chat/completions"
        replay = {"model": "mini-qwen", "messages": [{"role": "user", "content": "hello"}],
                  "max_tokens": 2, "temperature": 0, "seed": 123}
        for overrides, hit in [({}, False), ({}, True), ({"cache_prompt": False}, False),
                               ({}, False), ({}, True), ({"seed": 124}, False)]:
            _, answer = _http_json(url, "POST", {**replay, **overrides}, auth)
            assert answer["timings"]["cache_n"] == (answer["usage"]["prompt_tokens"] if hit else 0)

        # response_format json_object handling
        _, rf_res = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 3,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
            },
            headers=auth,
        )
        assert "json_valid" in rf_res

        # Disconnect cancellation during streaming SSE keeps server healthy
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            body_bytes = json.dumps({
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
            }).encode("utf-8")
            req_raw = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{port}\r\n"
                f"Authorization: Bearer {api_key}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body_bytes)}\r\n\r\n"
            ).encode("utf-8") + body_bytes
            s.sendall(req_raw)
            _ = s.recv(128)
        health_after = _http_json(f"{base}/health")[1]
        assert health_after["status"] == "ok"

        # Streaming SSE completion
        req_body = json.dumps({
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": True,
        }).encode("utf-8")
        sse_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json", **auth},
            method="POST",
        )
        events = []
        with urllib.request.urlopen(sse_req, timeout=15) as resp:
            assert "text/event-stream" in resp.headers.get("Content-Type", "")
            raw_sse = resp.read().decode("utf-8", errors="replace")
        for line in raw_sse.splitlines():
            if line.startswith("data: "):
                events.append(line[6:].strip())
        assert events[-1] == "[DONE]"
        assert len(events) >= 3

        # Telemetry, /aether/vision attach/detach & multimodal image_url, live budget, unload & reload
        _, tel = _http_json(f"{base}/aether/telemetry", headers=auth)
        assert tel["model_loaded"] is True
        assert tel["vision_loaded"] is False
        assert tel["prefix_cache_enabled"] is True
        assert tel["residency"]["duplicate_weight_bytes"] == 0

        _, vatt = _http_json(
            f"{base}/aether/vision",
            method="POST",
            body={"action": "attach"},
            headers=auth,
        )
        assert vatt["vision_loaded"] is True

        ppm_b64 = base64.b64encode(b"P6\n2 2\n255\n" + bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255])).decode("ascii")
        _, mm_res = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {"type": "image_url", "image_url": {"url": f"data:image/x-portable-pixmap;base64,{ppm_b64}"}},
                    ],
                }],
                "max_tokens": 3,
                "temperature": 0.0,
            },
            headers=auth,
        )
        assert mm_res["usage"]["prompt_tokens"] > 3

        png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAFElEQVR4nGP4z8DAAMPEgP///wMAkqEF+yQCrOYAAAAASUVORK5CYII="
        _, mm_png = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}},
                    ],
                }],
                "max_tokens": 3,
                "temperature": 0.0,
            },
            headers=auth,
        )
        assert mm_png["usage"]["prompt_tokens"] > 3

        _, vdet = _http_json(
            f"{base}/aether/vision",
            method="POST",
            body={"action": "detach"},
            headers=auth,
        )
        assert vdet["vision_loaded"] is False

        _, bud = _http_json(
            f"{base}/aether/budget",
            method="POST",
            body={"vram_budget_mb": 4096},
            headers=auth,
        )
        assert bud["budget"]["vram_bytes"] == 4096 * 1024 * 1024

        # Verify constrained JSON schema & required tool_calls on CPU server
        _, c_schema = _http_json(
            f"{base}/v1/chat/completions",
            method="POST",
            body={
                "messages": [{"role": "user", "content": "hello"}],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "flag",
                        "schema": {
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}},
                            "required": ["ok"],
                            "additionalProperties": False,
                        },
                    },
                },
                "max_tokens": 32,
                "temperature": 0.0,
            },
            headers=auth,
        )
        parsed_c = json.loads(c_schema["choices"][0]["message"]["content"])
        assert isinstance(parsed_c["ok"], bool)

        required_body = {
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "ping",
                    "parameters": {
                        "type": "object",
                        "properties": {"n": {"type": "boolean"}},
                        "required": ["n"],
                        "additionalProperties": False,
                    },
                },
            }],
            "tool_choice": "required",
            "max_tokens": 64,
            "temperature": 0.0,
        }
        url = f"{base}/v1/chat/completions"
        named = {"type": "function", "function": {"name": "ping"}}
        implicit = {"type": "function", "function": {"name": "ping", "parameters": {
            "properties": {"n": {"type": "boolean"}}, "required": ["n"],
            "additionalProperties": False}}}
        other = {"type": "function", "function": {"name": "pong", "parameters": {
            "type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}
        for stream in (False, True):
            for invalid in ({"tools": [implicit, other]},
                            {"messages": [{"content": "missing"}]},
                            {"messages": [{"role": 1, "content": "number"}]},
                            {"messages": [{"role": "developer", "content": "unknown"}]}):
                with pytest.raises(urllib.error.HTTPError) as err:
                    _http_json(url, "POST", dict(required_body, stream=stream, **invalid), auth)
                assert err.value.code == 400
                assert err.value.headers.get_content_type() == "application/json"
                assert json.load(err.value)["error"]["type"] == "invalid_request_error"
        for mode, tools in (("required", required_body["tools"]), ("required", [implicit]),
                            (named, [implicit, other])):
            request = dict(required_body, tool_choice=mode, tools=tools)
            _, response = _http_json(url, "POST", request, auth)
            assert response["choices"][0]["finish_reason"] == "tool_calls"
            fn = response["choices"][0]["message"]["tool_calls"][0]["function"]
            assert fn["name"] == "ping" and isinstance(json.loads(fn["arguments"])["n"], bool)
            events = _strict_sse(url, dict(request, stream=True), auth)
            assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
            deltas = [e["choices"][0]["delta"] for e in events]
            assert not any(d.get("content", "").strip() for d in deltas)
            calls = [c for d in deltas for c in d.get("tool_calls", [])]
            assert len(calls) == 1 and calls[0]["function"]["name"] == "ping"
            assert isinstance(json.loads(calls[0]["function"]["arguments"])["n"], bool)
        _, unl = _http_json(f"{base}/aether/unload", method="POST", body={}, headers=auth)
        assert unl["status"] == "unloaded"

        _, tel2 = _http_json(f"{base}/aether/telemetry", headers=auth)
        assert tel2["model_loaded"] is False

        _, rel = _http_json(
            f"{base}/aether/load",
            method="POST",
            body={"model": "mini-qwen-2", "device": "cpu", "ctx": 64},
            headers=auth,
        )
        assert rel["status"] == "loaded"
        assert rel["model"] == "mini-qwen-2"

        # This engine has a smaller context than the startup model. Derive
        # the exact remaining space from the formatted, tokenized chat.
        url = base + "/v1/chat/completions"
        turn = {"messages": [{"role": "user", "content": "hello"}], "temperature": 0}
        _, probe = _http_json(url, "POST", dict(turn, max_tokens=1), auth)
        remaining = 64 - probe["usage"]["prompt_tokens"]
        assert remaining > 1
        for alias in ("max_tokens", "max_completion_tokens"):
            for stream in (False, True):
                body = dict(turn, stream=stream)
                for count in (remaining + 1, 1_000_000_000, 2**31 - 1, 2**63 - 1):
                    with pytest.raises(urllib.error.HTTPError) as err:
                        _http_json(url, "POST", {**body, alias: count}, auth)
                    assert err.value.code == 400
                    assert err.value.headers.get_content_type() == "application/json"
                    assert json.load(err.value)["error"]["type"] == "invalid_request_error"
                exact = {**body, alias: remaining}
                if stream:
                    tail = _strict_sse(url, exact, auth)[-1]
                else:
                    _, tail = _http_json(url, "POST", exact, auth)
                assert tail["usage"]["total_tokens"] == 64
                assert tail["timings"]["cache_n"] > 0
        _, default = _http_json(url, "POST", turn, auth)
        assert default["usage"]["total_tokens"] == 64
        with pytest.raises(urllib.error.HTTPError) as err:
            _http_json(url, "POST", dict(turn, max_tokens=1, max_completion_tokens=1), auth)
        assert err.value.code == 400
        for extra in (remaining, remaining + 1):
            full = {"messages": [{"role": "user", "content": "hello" + "!" * extra}]}
            with pytest.raises(urllib.error.HTTPError) as err:
                _http_json(url, "POST", dict(full, stream=True, max_tokens=1), auth)
            assert err.value.code == 400
            assert "Prompt fills" in json.load(err.value)["error"]["message"]
    finally:
        _stop_server(proc)


@pytest.mark.parametrize("device", ["cpu", "cuda"] if os.getenv("AETHER_TEST_CUDA") == "1" else ["cpu"])
@pytest.mark.parametrize("target,cols,rows", [
    ("output", 16, 264), ("blk.0.ffn_down", 32, 16),
    ("blk.0.ssm_out", 32, 16), ("blk.0.ffn_down_shexp", 32, 16),
])
def test_native_lora_client(tmp_path: Path, device: str, target: str, cols: int, rows: int):
    model = tmp_path / "mini-qwen"
    _write_mini_model(model, printable=True, moe=target.endswith("_shexp"))
    if target.endswith("ssm_out"):
        model = _write_hybrid_gguf(model)
    adapter = tmp_path / "layer.gguf"
    second = tmp_path / "second.gguf"

    def string(text):
        return struct.pack("<Q", len(text)) + text.encode()

    header = b"GGUF" + struct.pack("<IQQ", 3, 2, 1)
    header += string("adapter.type") + struct.pack("<I", 8) + string("lora")
    for suffix, width, height, offset in [("a", cols, 1, 0), ("b", 1, rows, cols * 4)]:
        header += string(target + ".weight.lora_" + suffix)
        header += struct.pack("<IQQIQ", 2, width, height, 0, offset)
    a = np.ones(cols, dtype="<f4")
    b = np.zeros(rows, dtype="<f4")
    index = 32 if target == "output" else 2
    b[index:index + 2] = [1000, -1000]
    adapter.write_bytes(header + bytes(-len(header) % 32) + a.tobytes() + b.tobytes())
    # A second independently registered adapter cancels the first at half scale.
    second.write_bytes(header + bytes(-len(header) % 32) + a.tobytes() + (-2 * b).tobytes())
    port = _pick_free_port()
    proc = subprocess.Popen([
        str(_find_cli()), "serve", "--model", str(model), "--device", device,
        "--ctx", "128", "--port", str(port), "--api-key", "local-test", "--lora", str(adapter), "--lora", str(second),
    ])
    try:
        base = f"http://127.0.0.1:{port}"
        _wait_ready(base, proc)
        client = Path(__file__).resolve().parents[2] / "integrations/mana/native_lora_client.js"
        subprocess.run(["node", str(client), str(port), target], check=True, timeout=30)
        auth = {"Authorization": "Bearer local-test"}
        if device == "cuda":
            def usage():
                _, telemetry = _http_json(base + "/aether/telemetry", headers=auth)
                return telemetry["residency"]["vram_allocated_bytes"]

            initial = usage()
            assert initial > 0
            for count in (1, 2, 0):
                selected = [{"id": i, "scale": 1} for i in range(count)]
                _http_json(base + "/lora-adapters", "POST", selected, auth)
                # Rank-one pairs share two output-sized scratch buffers.
                extra = 4 * (count * (cols + rows) + 2 * rows) if count else 0
                assert usage() == initial + extra

        for bad in [b'[{"id":0,"scale":1,"scale":0}]', b'[{"id":0,"scale":1e999}]',
                    b'[{"id":0.0,"scale":1}]', b'[] junk']:
            req = urllib.request.Request(base + "/lora-adapters", data=bad, headers=auth)
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req, timeout=5)
            assert exc.value.code == 400
    finally:
        _stop_server(proc)

@pytest.mark.parametrize("pieces,count", [
    ([b"<thi", b"nk>plan</think><tool_", b'call>{"name":"ping","arg',
      b'uments":{"n":true}}</tool_', b"call>"], 1),
    ([b"<think>plan</think><tool_call>", b'{"name":"ping","arguments":{"n":true}}',
      b'</tool_call><tool_call>{"arguments":"{}",', b'"name":"pong"}</tool_call>'], 2),
    ([b"<think>plan</think><tool_call>bad</tool_call>", b'<tool_call>{"name":"ping"'], 0),
])
def test_function_tools_loopback(tmp_path, pieces, count):
    model = tmp_path / "calls"
    _write_mini_model(model, pieces=pieces)
    port = _pick_free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([str(_find_cli()), "serve", "--model", str(model), "--device", "cpu",
                             "--host", "127.0.0.1", "--ctx", "1024", "--port", str(port)])
    try:
        _wait_ready(base, proc)
        url = base + "/v1/chat/completions"
        tools = [{"type": "function", "function": {"name": name, "description": "Test",
                  "parameters": {"type": "object"}}} for name in ("ping", "pong")]
        body = {"messages": [{"role": "user", "content": "hello"}], "tools": tools,
                "temperature": 0, "max_tokens": 12}
        for mode in ("auto", "none"):
            expected = count if mode == "auto" else 0
            request = dict(body, tool_choice=mode)
            _, plain = _http_json(url, "POST", request)
            choice = plain["choices"][0]
            message = choice["message"]
            events = _strict_sse(url, dict(request, stream=True), {})
            deltas = [e["choices"][0]["delta"] for e in events]
            finish = "tool_calls" if expected else "stop"
            assert choice["finish_reason"] == events[-1]["choices"][0]["finish_reason"] == finish
            assert not message["content"] and not any(d.get("content") for d in deltas)
            assert message["reasoning_content"] == "".join(d.get("reasoning_content", "")
                                                            for d in deltas) == "plan"
            calls = message.get("tool_calls", [])
            streamed = [c for d in deltas for c in d.get("tool_calls", [])]
            assert len(calls) == len(streamed) == expected
            assert len({c["id"] for c in calls}) == expected
            for i, call in enumerate(calls):
                assert streamed[i]["index"] == i
                for item in (call, streamed[i]):
                    assert item["type"] == "function" and item["id"].startswith("call_")
                    assert item["function"]["name"] == ("ping", "pong")[i]
                    assert json.loads(item["function"]["arguments"]) == ({"n": True}, {})[i]
            if calls:
                results = [{"role": "tool", "tool_call_id": c["id"],
                            "name": c["function"]["name"], "content": "done"} for c in calls]
                history = body["messages"] + [message] + results
                assert _http_json(url, "POST", dict(body, messages=history))[0] == 200
        if count == 1:
            for bad in ({"tools": {}}, {"tools": [tools[0]] * 2}, {"tools": [{"type": "bad"}]},
                        {"tools": [{"type": "function", "function": {"name": "x", "parameters": []}}]},
                        {"tool_choice": "unknown"}, {"tool_choice": "required", "tools": []},
                        {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
                        {"messages": [{"role": "tool", "tool_call_id": "unknown", "content": "x"}]},
                        {"messages": [{"role": "assistant", "tool_calls": [{}]}]}):
                with pytest.raises(urllib.error.HTTPError) as err:
                    _http_json(url, "POST", dict(body, **bad))
                assert err.value.code == 400
                assert json.load(err.value)["error"]["type"] == "invalid_request_error"
    finally:
        _stop_server(proc)


def test_json_response_preserves_split_tool_tags(tmp_path):
    pieces = [b'{"text":"<tool_', b'call>literal</tool_', b'call><think>ok</think>"}']
    model = tmp_path / "literal"
    _write_mini_model(model, pieces=pieces)
    port = _pick_free_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen([str(_find_cli()), "serve", "--model", str(model), "--device", "cpu",
                             "--host", "127.0.0.1", "--ctx", "512", "--port", str(port)])
    try:
        _wait_ready(base, proc)
        url = base + "/v1/chat/completions"
        schema = {"type": "object", "properties": {"text": {"type": "string"}},
                  "required": ["text"], "additionalProperties": False}
        for fmt in ({"type": "json_object"},
                    {"type": "json_schema", "json_schema": {"name": "literal", "schema": schema}}):
            body = {"messages": [{"role": "user", "content": "hello"}],
                    "response_format": fmt, "temperature": 0, "max_tokens": 8}
            _, plain = _http_json(url, "POST", body)
            events = _strict_sse(url, dict(body, stream=True), {})
            deltas = [event["choices"][0]["delta"] for event in events]
            message = plain["choices"][0]["message"]
            assert not any("tool_calls" in part for part in [message, *deltas])
            assert message["content"] == b"".join(pieces).decode()
            assert "".join(d.get("content", "") for d in deltas) == message["content"]
    finally:
        _stop_server(proc)
