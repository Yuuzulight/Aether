#!/usr/bin/env bash
set -euo pipefail

echo "=== Aether Host Environment Check (POSIX) ==="
echo "OS: $(uname -s) $(uname -m)"

for tool in cmake c++ clang++ g++ nvcc nvidia-smi xcrun python3 pytest git; do
  if command -v "$tool" >/dev/null 2>&1; then
    echo "[OK]   $tool -> $(command -v "$tool")"
  else
    echo "[MISS] $tool"
  fi
done

if [[ "$(uname -s)" == "Darwin" ]]; then
  sysctl -n machdep.cpu.brand_string || true
  mem_bytes=$(sysctl -n hw.memsize || echo 0)
  echo "Unified Memory: $((mem_bytes / 1024 / 1024 / 1024)) GB"
  if xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    echo "[OK]   Metal shader compiler found"
  else
    echo "[MISS] Metal compiler (Xcode command line tools / Xcode required for Phase 8)"
  fi
fi

python3 -c "import importlib.util; mods=['torch','numpy','safetensors','transformers','pytest']; print('Python deps:', {m: bool(importlib.util.find_spec(m)) for m in mods})" || true
