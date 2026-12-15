import json
import math
import os
import pathlib
import subprocess
import tempfile
import urllib.request

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3ForCausalLM


def find_aether_cli() -> pathlib.Path:
    env_cli = os.environ.get("AETHER_CLI_PATH")
    if env_cli and pathlib.Path(env_cli).exists():
        return pathlib.Path(env_cli)
    root = pathlib.Path(__file__).resolve().parents[2]
    for c in [
        root / "build" / "Release" / "aether-cli.exe",
        root / "build" / "Release" / "aether-cli",
        root / "build" / "aether-cli.exe",
        root / "build" / "aether-cli",
    ]:
        if c.exists():
            return c
    pytest.fail("aether-cli binary not found")


def has_cuda_device(cli: pathlib.Path) -> bool:
    if os.environ.get("AETHER_SKIP_GPU_TESTS", "") == "1":
        return False
    proc = subprocess.run([str(cli), "devices", "--json"], capture_output=True, text=True, check=True)
    devs = json.loads(proc.stdout)
    return any(d.get("backend") == "cuda" and d.get("available") for d in devs)


def rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    inv = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv * w


def test_engram_pytorch_parity_cpu_cuda_and_http_attach():
    torch.manual_seed(2026)
    hidden = 32
    vocab = 64
    cfg = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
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
    model = Qwen3ForCausalLM(cfg).to(dtype=torch.float32).eval()

    # Engram parameters matching Aether StandaloneEngramRuntime equations (arXiv:2601.07372)
    min_n, max_n = 2, 3
    heads_per_order = 2
    head_dim = 8
    conv_k = 3
    page_rows = 8
    table_sizes = [17, 19, 23, 29]  # (2-gram h0,h1; 3-gram h0,h1)
    # Explicit 53-bit-safe integer multipliers so JSON preserves exact integer bits
    mults = [
        1000003, 2000003,
        3000017, 4000037,
        5000011, 6000011, 7000027,
        8000009, 9000011, 10000019,
    ]
    vocab_map = [i % 31 for i in range(vocab)]
    engram_dim = (max_n - min_n + 1) * heads_per_order * head_dim

    total_rows = sum(table_sizes)
    tables = torch.randn(total_rows, head_dim, dtype=torch.float32) * 0.25

    w_k = torch.randn(hidden, engram_dim, dtype=torch.float32) * 0.15
    w_v = torch.randn(hidden, engram_dim, dtype=torch.float32) * 0.15
    norm_h = torch.ones(hidden, dtype=torch.float32) + torch.randn(hidden) * 0.05
    norm_k = torch.ones(hidden, dtype=torch.float32) + torch.randn(hidden) * 0.05
    conv_norm = torch.ones(hidden, dtype=torch.float32) + torch.randn(hidden) * 0.05
    conv_w = torch.randn(hidden, conv_k, dtype=torch.float32) * 0.12

    prompt_ids = [2, 9, 14, 9, 5]

    def engram_forward_seq(x_seq: torch.Tensor, tokens: list[int]) -> torch.Tensor:
        # x_seq: [T, hidden]
        T = len(tokens)
        e_seq = []
        row_offsets = []
        acc_off = 0
        for ts in table_sizes:
            row_offsets.append(acc_off)
            acc_off += ts

        for t in range(T):
            vecs = []
            flat = 0
            m_off = 0
            for o_idx in range(max_n - min_n + 1):
                n = min_n + o_idx
                for _h in range(heads_per_order):
                    h_acc = 0
                    for k in range(n):
                        back = n - 1 - k
                        tok = tokens[t - back] if back <= t else 0
                        ctok = vocab_map[tok]
                        h_acc ^= (ctok * mults[m_off + k]) & 0xFFFFFFFFFFFFFFFF
                    row = row_offsets[flat] + (h_acc % table_sizes[flat])
                    vecs.append(tables[row])
                    m_off += n
                    flat += 1
            e_seq.append(torch.cat(vecs, dim=0))
        e_mat = torch.stack(e_seq, dim=0)  # [T, engram_dim]

        k_mat = e_mat @ w_k.t()
        v_mat = e_mat @ w_v.t()
        h_n = rms_norm_ref(x_seq, norm_h, 1e-6)
        k_n = rms_norm_ref(k_mat, norm_k, 1e-6)
        dots = (h_n * k_n).sum(dim=-1, keepdim=True) / math.sqrt(hidden)
        sq = torch.sign(dots) * torch.sqrt(torch.abs(dots))
        alpha = torch.sigmoid(sq)
        gated = alpha * v_mat  # [T, hidden]

        conv_in = rms_norm_ref(gated, conv_norm, 1e-6)  # [T, hidden]
        conv_out = torch.zeros_like(gated)
        for t in range(T):
            acc = torch.zeros(hidden, dtype=torch.float32)
            for j in range(conv_k):
                hist_pos = t - (conv_k - 1 - j)
                if hist_pos >= 0:
                    acc = acc + conv_in[hist_pos] * conv_w[:, j]
            conv_out[t] = F.silu(acc)
        return x_seq + gated + conv_out

    with torch.no_grad():
        # Hook Layer 0 pre-forward with PyTorch Engram reference
        def layer0_pre_hook(_mod, args):
            hidden_states = args[0]  # [1, T, hidden]
            updated = engram_forward_seq(hidden_states[0], prompt_ids).unsqueeze(0)
            return (updated,) + args[1:]

        handle = model.model.layers[0].register_forward_pre_hook(layer0_pre_hook)
        ref_out = model(input_ids=torch.tensor([prompt_ids], dtype=torch.long))
        ref_logits = ref_out.logits[0, -1].cpu().numpy()
        handle.remove()

    cli = find_aether_cli()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        model_dir = tmp_path / "qwen3_tiny"
        engram_dir = tmp_path / "engram_pkg"
        engram_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(model_dir, safe_serialization=True)

        ecfg = {
            "hidden_size": hidden,
            "min_ngram_size": min_n,
            "max_ngram_size": max_n,
            "num_heads_per_order": heads_per_order,
            "head_dim": head_dim,
            "conv_kernel_size": conv_k,
            "pad_token_id": 0,
            "rms_norm_eps": 1e-6,
            "use_sqrt_gate": True,
            "hash_mode": "xor_mul_mod",
            "table_dtype": "F32",
            "page_rows": page_rows,
            "layer_ids": [0],
            "table_sizes": table_sizes,
            "multipliers": mults,
            "compressed_vocab_map": vocab_map,
        }
        (engram_dir / "engram_config.json").write_text(json.dumps(ecfg), encoding="utf-8")
        save_file(
            {
                "engram.layers.0.w_k.weight": w_k,
                "engram.layers.0.w_v.weight": w_v,
                "engram.layers.0.norm_h.weight": norm_h,
                "engram.layers.0.norm_k.weight": norm_k,
                "engram.layers.0.conv_norm.weight": conv_norm,
                "engram.layers.0.conv.weight": conv_w,
            },
            str(engram_dir / "engram_weights.safetensors"),
        )
        total_pages = (total_rows + page_rows - 1) // page_rows
        padded_rows = total_pages * page_rows
        tables_padded = np.zeros((padded_rows, head_dim), dtype=np.float32)
        tables_padded[:total_rows] = tables.numpy()
        (engram_dir / "engram_tables.bin").write_bytes(tables_padded.tobytes())

        # CLI inspect
        ins = subprocess.run(
            [str(cli), "engram-inspect", str(engram_dir), "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        ins_json = json.loads(ins.stdout)
        assert ins_json["hidden_size"] == hidden
        assert ins_json["total_rows"] == total_rows

        tokens_csv = ",".join(str(x) for x in prompt_ids)
        cpu_logits_path = tmp_path / "cpu_logits.f32"
        subprocess.run(
            [
                str(cli),
                "forward",
                "--model",
                str(model_dir),
                "--engram",
                str(engram_dir),
                "--tokens",
                tokens_csv,
                "--logits-out",
                str(cpu_logits_path),
                "--ctx",
                "64",
                "--device",
                "cpu",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        cpu_logits = np.fromfile(cpu_logits_path, dtype=np.float32)
        assert float(np.max(np.abs(cpu_logits - ref_logits))) < 1e-4

        if has_cuda_device(cli):
            gpu_logits_path = tmp_path / "gpu_logits.f32"
            subprocess.run(
                [
                    str(cli),
                    "forward",
                    "--model",
                    str(model_dir),
                    "--engram",
                    str(engram_dir),
                    "--tokens",
                    tokens_csv,
                    "--logits-out",
                    str(gpu_logits_path),
                    "--ctx",
                    "64",
                    "--device",
                    "cuda",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            gpu_logits = np.fromfile(gpu_logits_path, dtype=np.float32)
            assert float(np.max(np.abs(gpu_logits - ref_logits))) < 1e-3

        # HTTP server dynamic /aether/engram attach/detach + /aether/memory telemetry
        srv = subprocess.Popen(
            [
                str(cli),
                "serve",
                "--model",
                str(model_dir),
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--ctx",
                "64",
                "--device",
                "cpu",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            line = srv.stdout.readline().strip()
            assert line
            port = json.loads(line)["port"]

            def req_json(method: str, path: str, body: dict | None = None) -> dict:
                data = json.dumps(body).encode("utf-8") if body is not None else None
                hdrs = {"Content-Type": "application/json"} if data is not None else {}
                r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=hdrs, method=method)
                with urllib.request.urlopen(r, timeout=30) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            mem0 = req_json("GET", "/aether/memory")
            assert mem0["engram_loaded"] is False

            att = req_json("POST", "/aether/engram", {"action": "attach", "path": str(engram_dir), "ram_budget_mb": 1})
            assert att["status"] == "attached"
            assert att["engram_loaded"] is True

            mem1 = req_json("GET", "/aether/memory")
            assert mem1["engram_loaded"] is True

            det = req_json("POST", "/aether/engram", {"action": "detach"})
            assert det["engram_loaded"] is False
        finally:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
