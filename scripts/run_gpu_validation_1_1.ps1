param(
  [Parameter(Mandatory)][string]$ModelPath,
  [string]$BuildDir = "build",
  [string]$OutDir = "benchmarks_out"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ModelPath = (Resolve-Path -LiteralPath $ModelPath).Path
$clOptions = $env:CL
$skip = $env:AETHER_SKIP_GPU_TESTS
$batch = $env:AETHER_CUDA_PREFILL_BATCH
$dot = $env:AETHER_CUDA_DP4A
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
  $env:CL = "$clOptions /MP1"
  $env:AETHER_SKIP_GPU_TESTS = $null
  $env:AETHER_CUDA_PREFILL_BATCH = "8"
  $env:AETHER_CUDA_DP4A = "0"
  $dir = (New-Item -ItemType Directory -Path (Join-Path $OutDir ("gpu_1_1_" + (Get-Date -Format yyyyMMdd_HHmmss)))).FullName
  Write-Host $dir
  cmake -S . -B $BuildDir -DCMAKE_BUILD_TYPE=Release | Tee-Object "$dir/configure.log"
  if ($LASTEXITCODE) { throw "Configure failed" }
  cmake --build $BuildDir --config Release --parallel 2 | Tee-Object "$dir/build.log"
  if ($LASTEXITCODE) { throw "Build failed" }
  $cli = Join-Path $BuildDir "Release/aether-cli.exe"
  $log = ctest --test-dir $BuildDir -C Release -j 1 -V --no-tests=error
  $code = $LASTEXITCODE
  $log | Set-Content "$dir/ctest.log"
  if ($code -or ($log -cmatch 'SKIPPED|Not Run(?! \(Disabled\))')) { throw "CTest failed or skipped tests" }
  $passed = @($log -match '\[       OK \]')
  if ($passed.Count -lt 71 -or ($log -cmatch 'Not Run' | Where-Object { $_ -notmatch 'CudaBackendTest\.Projection(Profile|Timing) ' })) {
    throw "Incomplete v1.1 suite"
  }
  foreach ($name in 'CudaBackendTest.AllKernelsMatchCpuReference','CudaBackendTest.QuantizedProjections',
    'EngramTest.StandalonePackageCpuCudaParityAndThreeTierPaging','CudaMoeStreamingTest.ChunkedEngram',
    'CudaMoeStreamingTest.MixedDenseMoe2','CudaMoeStreamingTest.MixedDenseMoe8',
    'CudaMoeStreamingTest.ChunkedMoe','CudaMoeStreamingTest.TightVramBudgetStreamsExpertsMatchesCpuAndResizesLive',
    'CudaMoeStreamingTest.ReusesInFlightSlotsAcrossPredictivePrefetchAndResize') {
    if (!($passed -like "* $name *")) { throw "Missing $name" }
  }

  $parity = @{ qwen3='not applicable'; qwen35='not applicable' }
  if ($ModelPath -like '*.gguf') {
    $metadata = & $cli inspect $ModelPath --json | ConvertFrom-Json
    if ($LASTEXITCODE) { throw "Model inspection failed" }
    # GGUF general.file_type 15 is MOSTLY_Q4_K_M.
    $arch = $metadata.architecture
    if ($arch -cin 'qwen3','qwen35' -and $metadata.file_type -eq 15) {
      $test = if ($arch -ceq 'qwen35') {
        'Qwen35HybridTest.RealCudaChunkAndRestoreParity'
      } else {
        'CudaBackendTest.Qwen3GroupedGraphMatchesEager'
      }
      $key = "AETHER_TEST_$($arch.ToUpperInvariant())_Q4_K_M"
      $previous = [Environment]::GetEnvironmentVariable($key)
      try {
        [Environment]::SetEnvironmentVariable($key, $ModelPath)
        $result = & (Join-Path $BuildDir "Release/test_cuda_$arch.exe")
        $code = $LASTEXITCODE
        $result | Set-Content "$dir/parity.log"
        if ($code -or ($result -cmatch 'SKIPPED') -or !($result -cmatch ('^\[       OK \] ' + [regex]::Escape($test) + ' '))) {
          throw "Missing or failed $test"
        }
        $parity[$arch] = 'passed'
      } finally {
        [Environment]::SetEnvironmentVariable($key, $previous)
      }
    }
  }
  Write-Host "Qwen3 graph parity $($parity.qwen3), Qwen3.5 hybrid parity $($parity.qwen35)"
  $fixtures = @{}
  foreach ($key in 'moe serial','moe grouped','engram serial','engram grouped') {
    $lines = @($log -match "fixture $key ")
    if ($lines.Count -ne 1 -or $lines[0] -notmatch 'tps=([0-9.e+]+) h2d=(\d+) bytes=(\d+) evictions=(\d+) vram=(\d+) ram=(\d+) backing=(\d+)$') {
      throw "Missing fixture data for $key"
    }
    $row = @{ tps=[double]$Matches[1]; h2d=[long]$Matches[2]; bytes_h2d=[long]$Matches[3]
      d2h_evictions=[long]$Matches[4]; vram=[long]$Matches[5]; ram=[long]$Matches[6]; backing=[long]$Matches[7] }
    if ($row.tps -le 0 -or [double]::IsInfinity($row.tps)) { throw "Invalid $key timing" }
    if ($key -like 'moe *') {
      $row.lookups = $row.vram + $row.ram + $row.backing
      if (!$row.h2d -or $row.h2d -ne ($row.ram + $row.backing) -or $row.bytes_h2d -ne (98304 * $row.h2d)) {
        throw "Invalid $key counters"
      }
      $row.vram_hit_rate = $row.vram / $row.lookups
    }
    $fixtures[$key] = $row
  }

  $tokens = 1..97 -join ','
  $runs = @()
  $modes = '8','32','64','dp4a'
  foreach ($round in 0..2) {
    foreach ($i in 0..3) {
      $mode = $modes[($round + $i) % 4]
      $env:AETHER_CUDA_PREFILL_BATCH = if ($mode -eq 'dp4a') { '8' } else { $mode }
      $env:AETHER_CUDA_DP4A = if ($mode -eq 'dp4a') { '1' } else { '0' }
      $raw = & $cli generate --model $ModelPath --ctx 256 --device cuda --tokens $tokens --json --max-tokens 32 --temp 0 --seed 42
      if ($LASTEXITCODE) { throw "Generation failed for $mode" }
      $r = $raw | ConvertFrom-Json
      if ($r.device -notmatch 'NVIDIA' -or ($r.prompt_tokens -join ',') -ne $tokens -or $r.generated_tokens.Count -ne 32) {
        throw "Unexpected CUDA workload for $mode"
      }
      foreach ($value in $r.prefill_tok_per_sec,$r.decode_tok_per_sec,$r.prefill_ms,$r.decode_ms,$r.vram_allocated_bytes) {
        if ($value -isnot [ValueType] -or !($value -gt 0) -or [double]::IsInfinity($value)) { throw "Invalid metric for $mode" }
      }
      $ids = $r.generated_tokens -join ','
      if (!$runs.Count) { $reference = $ids }
      if ($mode -ne 'dp4a' -and $ids -ne $reference) { throw "Greedy mismatch for $mode" }
      # Each invocation uses a fresh backend. Count only successful launches of
      # the requested kernel, even when the 97-token prompt also uses smaller tiles.
      $counts = $r.cuda_projection_launches
      $kernel = if ($mode -eq 'dp4a') { 'dp4a' } else { "b$mode" }
      $coverage = if ($counts.$kernel -eq 0) {
        'unsupported'
      } elseif (($mode -eq '32' -or $mode -eq '64') -and $counts.b8 -gt 0) {
        'partial'
      } else {
        'dispatched'
      }
      $runs += @{ requested_mode=$mode; coverage=$coverage; round=$round; same_ids=($ids -eq $reference); result=$r }
      Write-Host $mode $coverage $counts $r.prefill_tok_per_sec $r.decode_tok_per_sec ($ids -eq $reference)
    }
  }
  @{ model=$ModelPath; passed=$passed.Count; qwen3_q4_k_m_parity=$parity.qwen3; qwen35_q4_k_m_parity=$parity.qwen35; fixtures=$fixtures; runs=$runs } |
    ConvertTo-Json -Depth 8 | Set-Content "$dir/report.json" -Encoding UTF8
} finally {
  $env:CL = $clOptions
  $env:AETHER_SKIP_GPU_TESTS = $skip
  $env:AETHER_CUDA_PREFILL_BATCH = $batch
  $env:AETHER_CUDA_DP4A = $dot
  Pop-Location
}
