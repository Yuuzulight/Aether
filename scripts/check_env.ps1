Write-Host "=== Aether Host Environment Check (Windows) ==="

$tools = @("cmake", "ninja", "cl", "nvcc", "nvidia-smi", "python", "pytest", "git")
foreach ($t in $tools) {
    $cmd = Get-Command $t -ErrorAction SilentlyContinue
    if ($cmd) {
        Write-Host "[OK]   $t -> $($cmd.Source)"
    } else {
        Write-Host "[MISS] $t"
    }
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (Test-Path $vswhere) {
    $vsPath = & $vswhere -latest -products * -property installationPath
    if ($vsPath) {
        Write-Host "[OK]   Visual Studio / BuildTools -> $vsPath"
    }
}

$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
$ramGb = [Math]::Round(((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB), 2)
Write-Host "CPU: $cpu"
Write-Host "RAM: $ramGb GB"

if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
}

if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) {
    Write-Host "[NOTE] CUDA Toolkit (nvcc) not found on PATH. CUDA >= 12.8 is required for Phase 2 Blackwell (sm_120) kernels."
}

python -c "import importlib.util; mods=['torch','numpy','safetensors','transformers','pytest']; print('Python deps:', {m: bool(importlib.util.find_spec(m)) for m in mods})"
