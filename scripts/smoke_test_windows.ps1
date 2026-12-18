$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    & "$PSScriptRoot\check_env.ps1"
    Write-Host "=== Configuring & Building Aether (Release) ==="
    cmake -S . -B build -A x64
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    cmake --build build --config Release --parallel 2
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "=== Running C++ GoogleTest Suite ==="
    ctest -j 1 --test-dir build -C Release --output-on-failure
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "=== Running Python PyTorch Parity Suite ==="
    python -m pytest tests/python/test_pytorch_parity.py -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if ($env:AETHER_TEST_QWEN3_DIR) {
        Write-Host "=== Running Real Qwen3 Parity Suite ==="
        python -m pytest tests/python/test_qwen3_real_parity.py -v
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    if ($env:AETHER_TEST_GGUF_PATH) {
        Write-Host "=== Running Real GGUF Inspect Suite ==="
        python -m pytest tests/python/test_gguf_real_inspect.py -v
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}
