#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

bash "$SCRIPT_DIR/check_env.sh"

echo "=== Configuring & Building Aether (Release) ==="
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2

echo "=== Enumerating Backends (CPU & Apple Metal Unified Memory) ==="
./build/aether-cli devices --json

echo "=== Running C++ GoogleTest Suite ==="
ctest -j 1 --test-dir build --output-on-failure

echo "=== Running Python PyTorch Parity Suite ==="
python3 -m pytest tests/python/test_pytorch_parity.py -v

if [[ -n "${AETHER_TEST_QWEN3_DIR:-}" ]]; then
  echo "=== Running Real Qwen3 Parity Suite ==="
  python3 -m pytest tests/python/test_qwen3_real_parity.py -v
fi

if [[ -n "${AETHER_TEST_GGUF_PATH:-}" ]]; then
  echo "=== Running Real GGUF Inspect Suite ==="
  python3 -m pytest tests/python/test_gguf_real_inspect.py -v
fi
