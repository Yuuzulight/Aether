import json
import os
import pathlib
import subprocess

import pytest

from test_pytorch_parity import find_aether_cli


@pytest.mark.skipif(
    not os.environ.get("AETHER_TEST_GGUF_PATH"),
    reason="Set AETHER_TEST_GGUF_PATH to a local GGUF file to run real GGUF header/bounds validation",
)
def test_real_gguf_inspect_and_verify():
    gguf_path = pathlib.Path(os.environ["AETHER_TEST_GGUF_PATH"])
    assert gguf_path.is_file(), f"Missing GGUF file: {gguf_path}"

    cli = find_aether_cli()
    inspect_proc = subprocess.run(
        [str(cli), "inspect", str(gguf_path), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(inspect_proc.stdout)
    assert info["format"] == "gguf"
    assert info["version"] in (2, 3)
    assert info["tensor_count"] > 0
    assert info["kv_count"] > 0

    verify_proc = subprocess.run(
        [str(cli), "verify", str(gguf_path), "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    ver = json.loads(verify_proc.stdout)
    assert ver["ok"] is True
    assert len(ver["sha256"]) == 64
