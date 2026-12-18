"""Compare native adapters with independent NumPy weight merges on a tiny Qwen3."""
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from test_server_api import _find_cli, _write_mini_model


TARGETS = {
    "blk.0.attn_q": ("self_attn.q_proj", 16, 16),
    "blk.0.attn_k": ("self_attn.k_proj", 16, 8),
    "blk.0.attn_v": ("self_attn.v_proj", 16, 8),
    "blk.0.attn_output": ("self_attn.o_proj", 16, 16),
    "blk.0.ffn_gate": ("mlp.gate_proj", 16, 32),
    "blk.0.ffn_up": ("mlp.up_proj", 16, 32),
    "blk.0.ffn_down": ("mlp.down_proj", 32, 16),
    "output": ("lm_head", 16, 264),
}


def write_adapter(path, targets, seed, rank, alpha, fault=None):
    def string(value):
        return struct.pack("<Q", len(value)) + value.encode()

    rng = np.random.default_rng(seed)
    tensors, updates = {}, {}
    for target in targets:
        name, cols, rows = TARGETS[target]
        if target != "output":
            name = "model.layers.0." + name
        a = rng.normal(0, 0.2, (rank, cols)).astype("<f4")
        b = rng.normal(0, 0.2, (rows, rank)).astype("<f4")
        updates[name + ".weight"] = (alpha / rank if alpha else 1) * (b @ a)
        if fault == "unknown":
            target = "blk.1.attn_v"
        tensors[target + ".weight.lora_a"] = a.T if fault == "orientation" else a
        if fault != "missing":
            tensors[target + ".weight.lora_b"] = b[:, :1] if fault == "rank" else b
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2)
    header += string("adapter.type") + struct.pack("<I", 8) + string("lora")
    header += string("adapter.lora.alpha") + struct.pack("<If", 6, alpha)
    data = bytearray()
    for name, matrix in tensors.items():
        header += string(name) + struct.pack("<IQQIQ", 2, *matrix.shape[::-1], 0, len(data))
        data.extend(matrix.tobytes())
        data.extend(bytes(-len(data) % 32))
    path.write_bytes(header + bytes(-len(header) % 32) + data)
    return updates


def probe(model, device, paths=(), invalid=False):
    binary = _find_cli().with_name("lora_probe.exe" if os.name == "nt" else "lora_probe")
    output = model / "logits.bin"
    result = subprocess.run([binary, device, model, output, *paths], timeout=60)
    if invalid:
        assert result.returncode == 4
        return
    result.check_returncode()
    return np.fromfile(output, "<f4").reshape(-1, 2, 264)


def test_composition(tmp_path: Path):
    model = tmp_path / "base"
    _write_mini_model(model, {}, kv_heads=1)
    groups = [list(TARGETS), *([name] for name in TARGETS), list(TARGETS)]
    paths = [tmp_path / f"{i}.gguf" for i in range(len(groups))]
    updates = [write_adapter(path, group, i, 2 + i % 2, 4 if i % 2 == 0 else 0)
               for i, (path, group) in enumerate(zip(paths, groups))]
    cpu = probe(model, "cpu", paths)
    merged = tmp_path / "merged"

    def reference(delta):
        _write_mini_model(merged, delta, kv_heads=1)
        return probe(merged, "cpu")[0]

    errors = []
    for i, delta in enumerate(updates):
        expected = reference({k: 0.75 * v for k, v in delta.items()})
        assert np.max(np.abs(expected[0] - cpu[0, 0])) > 1e-4, groups[i]
        errors.append(np.max(np.abs(cpu[i + 1] - expected)))
        np.testing.assert_allclose(cpu[i + 1], expected, atol=1e-5)
    composition = reference({k: -0.5 * v + 1.25 * updates[-1][k] for k, v in updates[0].items()})
    print("CPU vs merged single and mixed", max(errors), np.max(np.abs(cpu[-6] - composition)))
    for device in (["cpu", "cuda"] if os.getenv("AETHER_TEST_CUDA") == "1" else ["cpu"]):
        actual = cpu if device == "cpu" else probe(model, device, paths)
        error = np.max(np.abs(actual - cpu))
        print(device, "max absolute difference from CPU", error)
        np.testing.assert_allclose(actual, cpu, atol=2e-4)
        for j in (-6, -3):
            np.testing.assert_allclose(actual[j], composition, atol=2e-4)
            assert actual[j].tobytes() == actual[j + 1].tobytes()
            assert actual[0].tobytes() == actual[j + 2].tobytes()


@pytest.mark.parametrize("fault", ["unknown", "orientation", "rank", "missing", "alpha"])
def test_invalid(tmp_path, fault):
    model = tmp_path / "base"
    _write_mini_model(model, kv_heads=1)
    path = tmp_path / "bad.gguf"
    write_adapter(path, ["blk.0.attn_v"], 1, 2, -1 if fault == "alpha" else 1, fault)
    probe(model, "cpu", [path], invalid=True)
