#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNELLE_HOME="${RUNELLE_HOME:-$HOME/.local/runelle}"
BIN_DIR="$RUNELLE_HOME/bin"
STDLIB="$RUNELLE_HOME/stdlib/stage4"
RT="$RUNELLE_HOME/runtime"
CC="${CC:-cc}"
OUT_DIR="$ROOT/target"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/aether-runelle-build.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

MODE="build"
if [[ "${1:-}" == "--test" ]]; then
  MODE="test"
elif [[ "${1:-}" == "--cross-check" ]]; then
  MODE="cross"
elif [[ "${1:-}" == "--check" ]]; then
  MODE="check"
elif [[ "${1:-}" == "--gpu-check" ]]; then
  MODE="gpu"
fi

mkdir -p "$OUT_DIR"

STDLIB_MODS=(
  "$STDLIB/mem.runelle"
  "$STDLIB/buf.runelle"
  "$STDLIB/vec.runelle"
  "$STDLIB/str.runelle"
  "$STDLIB/hashmap.runelle"
  "$STDLIB/path.runelle"
  "$STDLIB/io.runelle"
  "$STDLIB/sys64.runelle"
  "$STDLIB/gpu.runelle"
  "$STDLIB/png.runelle"
)

APP_LIBS=(
  "$ROOT/src/util.runelle"
  "$ROOT/src/json_raw.runelle"
  "$ROOT/src/gguf.runelle"
  "$ROOT/src/safetensors.runelle"
  "$ROOT/src/quant.runelle"
  "$ROOT/src/memory_tiers.runelle"
  "$ROOT/src/schedulers.runelle"
  "$ROOT/src/tokenizer.runelle"
  "$ROOT/src/cuda_runner.runelle"
  "$ROOT/src/lora.runelle"
  "$ROOT/src/vision.runelle"
  "$ROOT/src/transformer.runelle"
  "$ROOT/src/sampler.runelle"
  "$ROOT/src/server.runelle"
)

if [[ "$MODE" == "check" ]]; then
  for f in "${APP_LIBS[@]}" "$ROOT/src/main.runelle" "$ROOT/tests/unit_test.runelle"; do
    "$BIN_DIR/runelle" check "$f"
  done
  "$BIN_DIR/runelle-pkg" resolve "$ROOT"
  exit 0
fi

if [[ "$MODE" == "gpu" ]]; then
  GPU_SRC="$ROOT/src/gpu_kernels.runelle"
  echo "[gpu] compiling PTX (sm_120) via runellec-ptx..."
  "$BIN_DIR/runellec-ptx" --arch sm_120 "$GPU_SRC" > "$TMP_DIR/aether_sm120.ptx"
  test -s "$TMP_DIR/aether_sm120.ptx"
  echo "[gpu] compiling PTX (sm_80) via runellec-ptx..."
  "$BIN_DIR/runellec-ptx" --arch sm_80 "$GPU_SRC" > "$TMP_DIR/aether_sm80.ptx"
  test -s "$TMP_DIR/aether_sm80.ptx"
  if command -v ptxas >/dev/null 2>&1; then
    echo "[gpu] validating PTX with ptxas..."
    ptxas --gpu-name sm_80 "$TMP_DIR/aether_sm80.ptx" -o "$TMP_DIR/aether_sm80.cubin"
    ptxas --gpu-name sm_120 "$TMP_DIR/aether_sm120.ptx" -o "$TMP_DIR/aether_sm120.cubin"
  else
    echo "[gpu] ptxas not installed; skipping PTX assembly validation"
  fi
  echo "[gpu] compiling SPIR-V 1.0 via runellec-spirv..."
  "$BIN_DIR/runellec-spirv" --local-size 64 -o "$TMP_DIR/aether_kernels.spv" "$GPU_SRC"
  test -s "$TMP_DIR/aether_kernels.spv"
  if command -v spirv-val >/dev/null 2>&1; then
    echo "[gpu] validating SPIR-V binary with spirv-val..."
    spirv-val "$TMP_DIR/aether_kernels.spv"
  else
    echo "[gpu] spirv-val not installed; skipping SPIR-V validator"
  fi
  ls -lh "$TMP_DIR"/aether_sm*.ptx "$TMP_DIR"/aether_kernels.spv
  echo "[gpu] PTX (sm_80, sm_120) + SPIR-V 1.0 checks PASSED."
  exit 0
fi

combine_sources() {
  local entry="$1"
  local out="$2"
  : > "$out"
  for f in "${STDLIB_MODS[@]}" "${APP_LIBS[@]}"; do
    cat "$f" >> "$out"
    printf '\n' >> "$out"
  done
  cat "$entry" >> "$out"
  printf '\n' >> "$out"
}

if [[ "$MODE" == "cross" ]]; then
  COMB="$TMP_DIR/aether_combined.runelle"
  combine_sources "$ROOT/src/main.runelle" "$COMB"
  echo "[cross] combined size: $(wc -c < "$COMB") bytes ($(wc -l < "$COMB") lines)"
  echo "[cross] compiling linux-x64 object via rc4opt_3..."
  "$BIN_DIR/rc4opt_3" < "$COMB" > "$TMP_DIR/aether-x64.o"
  test -s "$TMP_DIR/aether-x64.o"
  echo "[cross] compiling win64 COFF object via rc4-win64..."
  "$BIN_DIR/rc4-win64" < "$COMB" > "$TMP_DIR/aether-win64.obj"
  test -s "$TMP_DIR/aether-win64.obj"
  echo "[cross] compiling linux-arm64 ELF object via rc4-arm64..."
  "$BIN_DIR/rc4-arm64" < "$COMB" > "$TMP_DIR/aether-arm64.o"
  test -s "$TMP_DIR/aether-arm64.o"
  echo "[cross] compiling darwin-arm64 Mach-O object via rc4-arm64 --format macho..."
  "$BIN_DIR/rc4-arm64" --format macho < "$COMB" > "$TMP_DIR/aether-darwin-arm64.o"
  test -s "$TMP_DIR/aether-darwin-arm64.o"
  ls -lh "$TMP_DIR"/aether-*.o "$TMP_DIR"/aether-*.obj
  echo "[cross] all 4 target codegen checks PASSED."
  exit 0
fi

compile_rt() {
  "$CC" -std=c11 -O2 -Wall -Wextra -Werror -c "$1" -o "$2"
}

build_binary() {
  local entry="$1"
  local out_bin="$2"
  local comb="$TMP_DIR/combined.runelle"
  combine_sources "$entry" "$comb"
  echo "[build] compiling Runelle sources ($(wc -l < "$comb") lines, $(wc -c < "$comb") bytes) with rc4opt_3..."
  "$BIN_DIR/rc4opt_3" < "$comb" > "$TMP_DIR/app.o"
  echo "[build] compiling Runelle 1.2 C11 runtimes (portable + sys64 + cuda) + aether_host_bridge.c..."
  compile_rt "$RT/runtime-stage4-portable.c" "$TMP_DIR/rt_base.o"
  compile_rt "$RT/runtime-stage4-sys64.c" "$TMP_DIR/rt_sys64.o"
  compile_rt "$RT/runtime-stage4-cuda.c" "$TMP_DIR/rt_cuda.o"
  compile_rt "$ROOT/runtime/aether_host_bridge.c" "$TMP_DIR/rt_bridge.o"
  echo "[build] linking $out_bin..."
  "$CC" -O2 \
    "$TMP_DIR/rt_base.o" \
    "$TMP_DIR/rt_sys64.o" \
    "$TMP_DIR/rt_cuda.o" \
    "$TMP_DIR/rt_bridge.o" \
    "$TMP_DIR/app.o" \
    -Wl,-z,noexecstack \
    -pthread -ldl -lm \
    -o "$out_bin"
  chmod +x "$out_bin"
  echo "[build] OK: $out_bin ($(wc -c < "$out_bin") bytes)"
}

if [[ "$MODE" == "test" ]]; then
  build_binary "$ROOT/tests/unit_test.runelle" "$OUT_DIR/aether_unit_test"
  "$OUT_DIR/aether_unit_test"
  exit 0
fi

build_binary "$ROOT/src/main.runelle" "$OUT_DIR/aether"
