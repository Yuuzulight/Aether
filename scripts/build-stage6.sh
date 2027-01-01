#!/usr/bin/env bash
set -euo pipefail

# Aether Runelle 2.0 Stage-6c Separate-Compilation (.rmi) Build & Native Test Script
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
S6_DIR="$ROOT/runelle/stage6"
OUT_DIR="${AETHER_S6_OUT:-$ROOT/runelle/target/stage6}"
CC="${CC:-gcc}"

# Locate Stage-6c rc6_3 compiler (priority: explicit RC6 env -> /tmp/rc6_shared/rc6_3 -> RUNELLE_HOME)
if [[ -n "${RC6:-}" ]]; then
  RC6_BIN="$RC6"
elif [[ -x "/tmp/rc6_shared/rc6_3" ]]; then
  RC6_BIN="/tmp/rc6_shared/rc6_3"
elif [[ -x "${RUNELLE_HOME:-$HOME/.local/runelle}/bin/rc6_3" ]]; then
  RC6_BIN="${RUNELLE_HOME:-$HOME/.local/runelle}/bin/rc6_3"
else
  echo "ERROR: Stage-6c compiler rc6_3 not found. Set RC6=/path/to/rc6_3." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

# Locate or compile Stage-6 runtime object (runtime-stage6-vheap.o)
if [[ -n "${RT6_OBJ:-}" && -f "$RT6_OBJ" ]]; then
  RT6_O="$RT6_OBJ"
elif [[ -f "/tmp/rc6_shared/runtime-stage6-vheap.o" ]]; then
  RT6_O="/tmp/rc6_shared/runtime-stage6-vheap.o"
elif [[ -n "${RT6_SRC:-}" && -f "$RT6_SRC" ]]; then
  RT6_O="$OUT_DIR/runtime-stage6-vheap.o"
  "$CC" -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -c "$RT6_SRC" -o "$RT6_O"
elif [[ -f "${RUNELLE_HOME:-$HOME/.local/runelle}/runtime/runtime-stage6-vheap.c" ]]; then
  RT6_O="$OUT_DIR/runtime-stage6-vheap.o"
  "$CC" -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -c "${RUNELLE_HOME:-$HOME/.local/runelle}/runtime/runtime-stage6-vheap.c" -o "$RT6_O"
elif [[ -f "$ROOT/../Runelle/bootstrap/linux/x64/stage6/runtime-stage6-vheap.c" ]]; then
  RT6_O="$OUT_DIR/runtime-stage6-vheap.o"
  "$CC" -std=c11 -O2 -Wall -Wextra -Werror -Wpedantic -c "$ROOT/../Runelle/bootstrap/linux/x64/stage6/runtime-stage6-vheap.c" -o "$RT6_O"
else
  echo "ERROR: runtime-stage6-vheap.o / .c not found. Set RT6_OBJ or RT6_SRC." >&2
  exit 1
fi

MODULES=(
  quant_s6
  memory_tiers_s6
  schedulers_s6
  sampler_s6
)

echo "[stage6] compiler: $RC6_BIN"
echo "[stage6] runtime:  $RT6_O"

OBJ_FILES=()
RMI_FLAGS=()

# 1. Separately compile each Aether Stage-6c module to .o + content-hashed .rmi
for mod in "${MODULES[@]}"; do
  src="$S6_DIR/${mod}.runelle"
  obj="$OUT_DIR/${mod}.o"
  rmi="$OUT_DIR/${mod}.rmi"
  "$RC6_BIN" "$src" --lib --emit-rmi "$rmi" -o "$obj"
  hash_line="$(grep -m1 '^HASH ' "$rmi" || true)"
  echo "[stage6] built ${mod}.o ($(wc -c < "$obj") B) + ${mod}.rmi (${hash_line})"
  OBJ_FILES+=("$obj")
  RMI_FLAGS+=(--import-rmi "$rmi")
done

# 2. Compile test driver importing ONLY the .rmi module interfaces
TEST_SRC="$S6_DIR/aether_s6_test.runelle"
TEST_OBJ="$OUT_DIR/aether_s6_test.o"
TEST_BIN="$OUT_DIR/aether_s6_test"

"$RC6_BIN" "$TEST_SRC" "${RMI_FLAGS[@]}" -o "$TEST_OBJ"
echo "[stage6] built aether_s6_test.o ($(wc -c < "$TEST_OBJ") B)"

# 3. Link native executable with zero Stage-4 dependencies (libc.so.6 only)
"$CC" -no-pie "$TEST_OBJ" "${OBJ_FILES[@]}" "$RT6_O" -Wl,-z,noexecstack -o "$TEST_BIN"
chmod +x "$TEST_BIN"
echo "[stage6] linked $TEST_BIN ($(wc -c < "$TEST_BIN") B)"

# 4. Optional 4-target cross-OS object check (--cross-check)
if [[ "${1:-}" == "--cross-check" ]]; then
  for tgt in win64-coff arm64-elf arm64-macho; do
    ext=".o"
    if [[ "$tgt" == "win64-coff" ]]; then ext=".obj"; fi
    for mod in "${MODULES[@]}"; do
      "$RC6_BIN" "$S6_DIR/${mod}.runelle" --lib --target "$tgt" -o "$OUT_DIR/${mod}_${tgt}${ext}"
    done
    "$RC6_BIN" "$TEST_SRC" "${RMI_FLAGS[@]}" --target "$tgt" -o "$OUT_DIR/aether_s6_test_${tgt}${ext}"
    echo "[stage6] cross-target OK: $tgt (5/5 objects)"
  done
fi

# 5. Run native Stage-6c test suite (unless --build-only passed)
if [[ "${1:-}" != "--build-only" ]]; then
  echo "[stage6] running $TEST_BIN..."
  "$TEST_BIN"
  echo "[stage6] ALL Aether Stage-6c assertions PASSED (exit 0)."
fi
