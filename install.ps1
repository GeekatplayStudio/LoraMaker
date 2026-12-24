# Geekatplay LoRA Maker - PowerShell Automated Installer
# Geekatplay Studio - Vladimir Chopine
# Repository: https://github.com/GeekatplayStudio/LoraMaker.git
#
# Creates .\venv, installs PyTorch with the CUDA build that matches the GPU, installs requirements.txt
# and verifies the trainer stack.  Re-running upgrades an existing environment in place.

[CmdletBinding()]
param(
    [ValidateSet("auto", "cu126", "cu130", "cpu")]
    [string]$Torch = "auto"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  Geekatplay LoRA Maker - Automated Installation" -ForegroundColor Yellow
Write-Host "  Geekatplay Studio - Vladimir Chopine" -ForegroundColor White
Write-Host "  https://github.com/GeekatplayStudio/LoraMaker.git" -ForegroundColor Gray
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host ""

# 1. Python
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pythonCmd) {
    Write-Host "[ERROR] Python was not found in your system PATH." -ForegroundColor Red
    Write-Host "Install Python 3.10 - 3.12 from https://www.python.org/downloads/ and tick 'Add Python to PATH'." -ForegroundColor Yellow
    exit 1
}
$pyVersion = & python -c "import sys; print('%d.%d.%d' % sys.version_info[:3])"
Write-Host "[INFO] Detected Python $pyVersion" -ForegroundColor Green
$isCompatible = & python -c "import sys; print(sys.version_info >= (3, 10) and sys.version_info < (3, 14))"
if ($isCompatible.Trim() -ne "True") {
    Write-Host "[ERROR] Python 3.10 - 3.13 is required. Found $pyVersion." -ForegroundColor Red
    exit 1
}

# 2. Virtual environment
$venvPath = Join-Path $PSScriptRoot "venv"
$venvPython = Join-Path $venvPath "Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[INFO] Creating virtual environment in .\venv ..." -ForegroundColor Cyan
    & python -m venv venv
    Write-Host "[INFO] Virtual environment created." -ForegroundColor Green
} else {
    Write-Host "[INFO] Existing virtual environment found in .\venv (packages will be upgraded in place)." -ForegroundColor Cyan
}

# 3. pip
Write-Host "[INFO] Upgrading pip, setuptools and wheel..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade pip setuptools wheel --quiet

# 4. PyTorch build selection.
#    cu126 : NVIDIA driver >= 528, GPUs up to RTX 40xx / Ada (widest compatibility)
#    cu130 : NVIDIA driver >= 580, required for RTX 50xx / Blackwell (compute capability 12.x)
#    cpu   : no NVIDIA GPU
$torchIndex = ""
$choice = $Torch
if ($choice -eq "auto") {
    $choice = "cpu"
    $nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if ($nvidiaSmi) {
        try {
            $q = (& nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>$null | Select-Object -First 1)
            if ($q) {
                $parts = $q.Split(",") | ForEach-Object { $_.Trim() }
                $gpuName = $parts[0]; $driver = [double]($parts[1].Split(".")[0]); $cc = [double]$parts[2]
                Write-Host "[INFO] NVIDIA GPU: $gpuName | driver $($parts[1]) | compute capability $cc" -ForegroundColor Green
                if ($cc -ge 12.0 -or $driver -ge 580) { $choice = "cu130" } else { $choice = "cu126" }
                if ($cc -ge 12.0 -and $driver -lt 580) { Write-Host "[WARN] RTX 50-series needs driver 580+ for CUDA 13; please update the NVIDIA driver." -ForegroundColor Yellow }
            }
        } catch {
            Write-Host "[WARN] nvidia-smi query failed ($_); falling back to cu126." -ForegroundColor Yellow
            $choice = "cu126"
        }
    } else {
        Write-Host "[WARN] nvidia-smi not found: installing CPU-only PyTorch (training will be very slow)." -ForegroundColor Yellow
    }
}
switch ($choice) {
    "cu126" { $torchIndex = "https://download.pytorch.org/whl/cu126" }
    "cu130" { $torchIndex = "https://download.pytorch.org/whl/cu130" }
    "cpu"   { $torchIndex = "https://download.pytorch.org/whl/cpu" }
}
Write-Host "[INFO] Installing PyTorch ($choice) from $torchIndex ..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade torch torchvision --index-url $torchIndex
# torchaudio is not used and a stale copy breaks imports after a torch upgrade
& $venvPython -m pip uninstall -y torchaudio 2>$null | Out-Null

# 5. Requirements
Write-Host "`n[INFO] Installing studio packages from requirements.txt..." -ForegroundColor Cyan
& $venvPython -m pip install --upgrade -r requirements.txt

# 6. Verification
Write-Host "`n[INFO] Verifying environment health..." -ForegroundColor Cyan
$check = @'
import torch, diffusers, transformers, peft, accelerate, cv2, fastapi, uvicorn, safetensors, ollama
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print("  [OK] torch", torch.__version__, "| CUDA", torch.cuda.is_available(), "|", gpu)
print("  [OK] diffusers", diffusers.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__, "| accelerate", accelerate.__version__)
try:
    import bitsandbytes; print("  [OK] bitsandbytes", bitsandbytes.__version__, "(8-bit AdamW available)")
except Exception as e:
    print("  [WARN] bitsandbytes unavailable:", e, "- the trainer will use plain AdamW")
try:
    import prodigyopt; print("  [OK] prodigyopt (Prodigy optimizer available)")
except Exception:
    print("  [WARN] prodigyopt unavailable - Prodigy optimizer option falls back to AdamW")
'@
& $venvPython -c $check
if ($LASTEXITCODE -ne 0) { Write-Host "[ERROR] Verification failed; see the messages above." -ForegroundColor Red; exit 1 }

Write-Host "`n==============================================================" -ForegroundColor Green
Write-Host "  Geekatplay LoRA Maker installation completed successfully." -ForegroundColor Green
Write-Host "  Launch anytime with: .\start.bat or .\start.ps1" -ForegroundColor Yellow
Write-Host "  Optional (FLUX / SD3 training): .\install_kohya.ps1" -ForegroundColor Yellow
Write-Host "==============================================================" -ForegroundColor Green
Write-Host ""
