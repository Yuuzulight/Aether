#!/usr/bin/env python3
"""Reproducible cross-engine & multi-workload benchmark suite for Aether vs baseline engines."""

import argparse
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


WORKLOADS = [
    ("conversation", "Reply politely in one short paragraph explaining what a KV cache is."),
    ("summarization", "Summarize in 2 bullet points: Transformer attention scales quadratically with context length, while GQA reduces KV cache memory by sharing keys and values across query head groups."),
    ("translation", "Translate to French cleanly: The hardware-adaptive inference engine keeps active tensors in GPU VRAM."),
    ("math", "Solve step by step carefully: What is 17 * 24 + 35?"),
    ("coding", "Write a concise Python function is_prime(n: int) -> bool that checks primality."),
    ("tool_calling", "You have access to get_weather(city). To call it, output <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call> and nothing else."),
    ("structured_json", "Return strictly valid JSON matching {\"engine\":\"aether\",\"status\":\"ok\",\"count\":3} with no markdown."),
]


def pick_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def query_gpu_stats() -> dict:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {
            "gpu_name": first[0].strip(),
            "vram_used_mib": float(first[1].strip()),
            "vram_total_mib": float(first[2].strip()),
            "power_w": float(first[3].strip()) if len(first) > 3 and first[3].strip() not in ("", "[N/A]") else None,
        }
    except Exception:
        return {}


def wait_http_health(url: str, proc: subprocess.Popen, timeout: float = 90.0) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited prematurely (rc={proc.returncode})")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
                if r.status == 200:
                    return (time.perf_counter() - t0) * 1000.0
        except Exception:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"Server did not become healthy at {url}")


def http_post_json(url: str, body: dict, timeout: float = 180.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    data["_wall_ms"] = (time.perf_counter() - t0) * 1000.0
    return data


def http_stream_ttft(url: str, body: dict, timeout: float = 180.0) -> dict:
    payload = dict(body)
    payload["stream"] = True
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = []
    tail = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            val = line[5:].strip()
            if val == "[DONE]":
                break
            evt = json.loads(val)
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if txt:
                    chunks.append(txt)
            if "timings" in evt or "usage" in evt:
                tail = evt
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ttft_ms": ttft_ms or total_ms,
        "wall_ms": total_ms,
        "chunk_count": len(chunks),
        "text": "".join(chunks),
        "timings": tail.get("timings", {}),
        "usage": tail.get("usage", {}),
    }


def benchmark_aether_cli_generate(cli: Path, model_dir: Path, device: str, ctx: int, max_tokens: int, prompt: str) -> dict:
    chat_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    t0 = time.perf_counter()
    out = subprocess.check_output(
        [
            str(cli), "generate",
            "--model", str(model_dir),
            "--prompt", chat_prompt,
            "--ctx", str(ctx),
            "--max-tokens", str(max_tokens),
            "--temp", "0.0",
            "--device", device,
            "--json",
        ],
        text=True,
        timeout=300,
    )
    wall_ms = (time.perf_counter() - t0) * 1000.0
    res = json.loads(out.strip().splitlines()[-1])
    res["wall_ms"] = wall_ms
    return res


def benchmark_aether_server(cli: Path, model_dir: Path, device: str, ctx: int, max_tokens: int, workloads: list, run_long_ctx: bool) -> dict:
    port = pick_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [str(cli), "serve", "--model", str(model_dir), "--host", "127.0.0.1", "--port", str(port), "--device", device, "--ctx", str(ctx)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    results = []
    long_ctx_res = None
    tel = {}
    gpu_peak = {}
    startup_ms = 0.0
    try:
        startup_ms = wait_http_health(base, proc)
        for name, prompt in workloads:
            resp = http_stream_ttft(
                f"{base}/v1/chat/completions",
                {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.0},
            )
            results.append({"workload": name, **resp})
        if run_long_ctx:
            long_prompt = ("Aether heterogeneous memory scheduler. " * 256).strip()
            long_resp = http_stream_ttft(
                f"{base}/v1/chat/completions",
                {"messages": [{"role": "user", "content": long_prompt}], "max_tokens": 32, "temperature": 0.0},
                timeout=300.0,
            )
            long_ctx_res = long_resp
        with urllib.request.urlopen(f"{base}/aether/telemetry", timeout=10) as r:
            tel = json.loads(r.read().decode("utf-8"))
        gpu_peak = query_gpu_stats()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return {
        "engine": f"aether-server ({device})",
        "startup_ms": startup_ms,
        "telemetry": tel,
        "gpu_after": gpu_peak,
        "workloads": results,
        "long_context": long_ctx_res,
    }


def benchmark_llama_server(llama_exe: Path, gguf_path: Path, ctx: int, max_tokens: int, workloads: list, run_long_ctx: bool) -> dict:
    port = pick_port()
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [str(llama_exe), "-m", str(gguf_path), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-ngl", "99"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    results = []
    long_ctx_res = None
    gpu_peak = {}
    startup_ms = 0.0
    try:
        startup_ms = wait_http_health(base, proc)
        for name, prompt in workloads:
            resp = http_stream_ttft(
                f"{base}/v1/chat/completions",
                {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.0},
            )
            results.append({"workload": name, **resp})
        if run_long_ctx:
            long_prompt = ("Aether heterogeneous memory scheduler. " * 256).strip()
            long_resp = http_stream_ttft(
                f"{base}/v1/chat/completions",
                {"messages": [{"role": "user", "content": long_prompt}], "max_tokens": 32, "temperature": 0.0},
                timeout=300.0,
            )
            long_ctx_res = long_resp
        gpu_peak = query_gpu_stats()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    return {
        "engine": f"llama-server ({gguf_path.name})",
        "startup_ms": startup_ms,
        "gpu_after": gpu_peak,
        "workloads": results,
        "long_context": long_ctx_res,
    }


def main():
    ap = argparse.ArgumentParser(description="Aether cross-engine & multi-workload benchmark suite")
    ap.add_argument("--aether-cli", required=True, type=Path)
    ap.add_argument("--model-hf", required=True, type=Path)
    ap.add_argument("--gguf-bf16", type=Path, default=None)
    ap.add_argument("--gguf-q4", type=Path, default=None)
    ap.add_argument("--llama-server", type=Path, default=None)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    report = {"hardware": query_gpu_stats(), "runs": [], "cpu_spot_checks": []}
    tmp_root = Path(tempfile.mkdtemp(prefix="aether_bench_"))
    try:
        aq8_dir = tmp_root / "model_aq8"
        aq4_dir = tmp_root / "model_aq4"
        subprocess.check_call([str(args.aether_cli), "quantize", "--model", str(args.model_hf), "--out", str(aq8_dir), "--format", "aq8_0", "--json"])
        subprocess.check_call([str(args.aether_cli), "quantize", "--model", str(args.model_hf), "--out", str(aq4_dir), "--format", "aq4_0", "--json"])

        # Short CPU CLI spot checks across BF16, AQ8_0, AQ4_0
        for label, mdir in [("aether-cpu-bf16", args.model_hf), ("aether-cpu-aq8", aq8_dir), ("aether-cpu-aq4", aq4_dir)]:
            spot = benchmark_aether_cli_generate(args.aether_cli, mdir, "cpu", 256, 16, WORKLOADS[0][1])
            report["cpu_spot_checks"].append({"label": label, **spot})

        # Aether CUDA server across BF16, AQ8_0, AQ4_0
        for label, mdir in [("bf16", args.model_hf), ("aq8_0", aq8_dir), ("aq4_0", aq4_dir)]:
            r = benchmark_aether_server(args.aether_cli, mdir, "cuda", args.ctx, args.max_tokens, WORKLOADS, run_long_ctx=True)
            r["variant"] = label
            report["runs"].append(r)

        # llama-server baseline runs (sequential so VRAM never overlaps)
        if args.llama_server and args.llama_server.exists():
            for gguf in [args.gguf_bf16, args.gguf_q4]:
                if gguf and gguf.exists():
                    report["runs"].append(
                        benchmark_llama_server(args.llama_server, gguf, args.ctx, args.max_tokens, WORKLOADS, run_long_ctx=True)
                    )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    payload = json.dumps(report, indent=2)
    if args.out_json:
        args.out_json.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
