param(
  [Parameter(Mandatory = $true)]
  [string]$ModelPath,

  [string]$BuildDir = "build",
  [string]$OutDir = "benchmarks/results",
  [string]$LlamaServerBin = "",
  [string]$Prompt = "Explain the design trade-offs of three-tier LLM weight placement in one paragraph.",
  [int]$Ctx = 512,
  [int]$MaxTokens = 64
)

$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot
try {
  if (-not (Test-Path $ModelPath)) {
    throw "ModelPath does not exist: $ModelPath"
  }

  $Cli = Join-Path $RepoRoot "$BuildDir\Release\aether-cli.exe"
  if (-not (Test-Path $Cli)) {
    throw "aether-cli.exe not found at $Cli. Build Release first."
  }

  # Ensure GPU tests are enabled when user runs this validation script.
  Remove-Item Env:AETHER_SKIP_GPU_TESTS -ErrorAction SilentlyContinue

  Write-Host "=== [1/4] Full CTest (CUDA PTX, Batched GEMM, Q4_K/Q6_K, Vulkan SPIR-V) ==="
  ctest -j 1 --test-dir $BuildDir -C Release --output-on-failure
  if ($LASTEXITCODE -ne 0) { throw "CTest GPU validation failed with code $LASTEXITCODE" }

  Write-Host "=== [2/4] Device Enumeration ==="
  $DevicesJson = & $Cli devices --json | Out-String
  if ($LASTEXITCODE -ne 0) { throw "aether-cli devices failed" }
  Write-Host $DevicesJson.Trim()

  Write-Host "=== [3/4] CPU vs CUDA Greedy Parity & v1.0 Mode Benchmarks ==="
  function Invoke-AetherGen([string]$Device, [string]$KvQuant, [bool]$Spec) {
    $argsList = @(
      "generate",
      "--model", $ModelPath,
      "--prompt", $Prompt,
      "--ctx", "$Ctx",
      "--max-tokens", "$MaxTokens",
      "--temp", "0.0",
      "--device", $Device,
      "--kv-quant", $KvQuant,
      "--json"
    )
    if ($Spec) { $argsList += "--speculative" }
    $raw = & $Cli @argsList | Out-String
    if ($LASTEXITCODE -ne 0) { throw "aether-cli generate ($Device / $KvQuant / spec=$Spec) failed" }
    return ($raw.Trim() | ConvertFrom-Json)
  }

  $CpuParity = Invoke-AetherGen "cpu" "none" $false
  $CudaF32 = Invoke-AetherGen "cuda" "none" $false
  $CudaQ8 = Invoke-AetherGen "cuda" "aq8_0" $false
  $CudaSpec = Invoke-AetherGen "cuda" "aq8_0" $true

  # Compare shared prefix tokens between CPU (16 max) or full tokens
  $cpuIds = ($CpuParity.generated_tokens | Select-Object -First 8) -join ","
  $cudaIds = ($CudaF32.generated_tokens | Select-Object -First 8) -join ","
  $cudaQ8Ids = ($CudaQ8.generated_tokens | Select-Object -First 8) -join ","
  $cudaSpecIds = ($CudaSpec.generated_tokens | Select-Object -First 8) -join ","
  Write-Host "CPU first-8 tokens      : [$cpuIds]"
  Write-Host "CUDA F32 first-8 tokens : [$cudaIds]"
  Write-Host "CUDA AQ8 first-8 tokens : [$cudaQ8Ids]"
  Write-Host "CUDA Spec first-8 tokens: [$cudaSpecIds]"

  $LlamaResult = $null
  if ($LlamaServerBin -and (Test-Path $LlamaServerBin) -and ($ModelPath -match '\.gguf$')) {
    Write-Host "=== [4/4] Optional llama.cpp Comparison ==="
    $Py = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    if (Test-Path $Py) {
      Write-Host "Running Python parity check against local checkpoint..."
      $env:AETHER_TEST_GGUF_PATH = $ModelPath
      & $Py -m pytest tests/python/test_gguf_real_inspect.py -v
    }
  } else {
    Write-Host "=== [4/4] Skipping llama-server comparison (pass -LlamaServerBin with a .gguf model to compare) ==="
  }

  New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
  $Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
  $JsonPath = Join-Path $OutDir "gpu_validation_1_0_$Stamp.json"
  $MdPath = Join-Path $OutDir "gpu_validation_1_0_$Stamp.md"

  $Report = [ordered]@{
    timestamp_utc = (Get-Date).ToUniversalTime().ToString("o")
    model_path = (Resolve-Path $ModelPath).Path
    ctx = $Ctx
    max_tokens = $MaxTokens
    runs = @{
      cpu_f32 = $CpuParity
      cuda_f32_kv = $CudaF32
      cuda_q8_kv = $CudaQ8
      cuda_q8_kv_speculative = $CudaSpec
    }
  }
  $Report | ConvertTo-Json -Depth 8 | Set-Content -Path $JsonPath -Encoding UTF8

  $Md = @"
# Aether v1.0.0 GPU Validation Report

- **Timestamp (UTC):** $($Report.timestamp_utc)
- **Model:** ``$(Split-Path -Leaf $ModelPath)``
- **Context / MaxTokens:** $Ctx / $MaxTokens

| Configuration | Device | Prefill (``tok/s``) | Decode (``tok/s``) | TTFT (``ms``) | VRAM Allocated (``B``) | Spec Accepted / Drafted |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| CPU Reference (``F32 KV``) | $($CpuParity.device) | $([math]::Round($CpuParity.prefill_tok_per_sec, 2)) | $([math]::Round($CpuParity.decode_tok_per_sec, 2)) | $([math]::Round($CpuParity.ttft_ms, 1)) | $($CpuParity.vram_allocated_bytes) | $($CpuParity.speculative_accepted) / $($CpuParity.speculative_drafted) |
| CUDA (``F32 KV``, batched b8) | $($CudaF32.device) | $([math]::Round($CudaF32.prefill_tok_per_sec, 2)) | $([math]::Round($CudaF32.decode_tok_per_sec, 2)) | $([math]::Round($CudaF32.ttft_ms, 1)) | $($CudaF32.vram_allocated_bytes) | $($CudaF32.speculative_accepted) / $($CudaF32.speculative_drafted) |
| CUDA (``AQ8_0 KV``, batched b8) | $($CudaQ8.device) | $([math]::Round($CudaQ8.prefill_tok_per_sec, 2)) | $([math]::Round($CudaQ8.decode_tok_per_sec, 2)) | $([math]::Round($CudaQ8.ttft_ms, 1)) | $($CudaQ8.vram_allocated_bytes) | $($CudaQ8.speculative_accepted) / $($CudaQ8.speculative_drafted) |
| CUDA (``AQ8_0 KV``, ``--speculative``) | $($CudaSpec.device) | $([math]::Round($CudaSpec.prefill_tok_per_sec, 2)) | $([math]::Round($CudaSpec.decode_tok_per_sec, 2)) | $([math]::Round($CudaSpec.ttft_ms, 1)) | $($CudaSpec.vram_allocated_bytes) | $($CudaSpec.speculative_accepted) / $($CudaSpec.speculative_drafted) |

- CPU vs CUDA F32 first-8 greedy match: ``[$cpuIds]`` == ``[$cudaIds]`` ($($cpuIds -eq $cudaIds))
- CUDA AQ8 vs CUDA Speculative first-8 greedy match: ``[$cudaQ8Ids]`` == ``[$cudaSpecIds]`` ($($cudaQ8Ids -eq $cudaSpecIds))
"@
  Set-Content -Path $MdPath -Value $Md -Encoding UTF8
  Write-Host "Saved reports: $JsonPath and $MdPath"
} finally {
  Pop-Location
}
