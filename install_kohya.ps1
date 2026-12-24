# Geekatplay LoRA Maker - optional kohya sd-scripts environment (needed only for FLUX / SD3 LoRA training)
# Creates external\sd-scripts (sd3 branch) with its own virtual environment so its pinned
# dependency versions never conflict with the studio's environment.
#
# Usage:  .\install_kohya.ps1            (installs into .\external\sd-scripts + .\external\kohya_venv)
#         .\install_kohya.ps1 -Root D:\kohya   (custom location)

[CmdletBinding()]
param(
    [string]$Root = "",
    [string]$Branch = "sd3",
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu126"
)

$ErrorActionPreference = "Stop"
# $PSScriptRoot is not available while param() defaults are evaluated, so resolve the default here.
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Root) { $Root = Join-Path $ScriptDir "external" }
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  kohya sd-scripts installer (FLUX / SD3 backend)" -ForegroundColor Yellow
Write-Host "==============================================================" -ForegroundColor Cyan

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Write-Host "[ERROR] git is required (https://git-scm.com)." -ForegroundColor Red; exit 1 }
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { Write-Host "[ERROR] python 3.10+ is required." -ForegroundColor Red; exit 1 }

New-Item -ItemType Directory -Force -Path $Root | Out-Null
$scripts = Join-Path $Root "sd-scripts"
$venv = Join-Path $Root "kohya_venv"

if (-not (Test-Path (Join-Path $scripts "library"))) {
    Write-Host "[INFO] Cloning kohya-ss/sd-scripts ($Branch branch)..." -ForegroundColor Cyan
    git clone --depth 1 --branch $Branch https://github.com/kohya-ss/sd-scripts.git $scripts
} else {
    Write-Host "[INFO] sd-scripts already present at $scripts" -ForegroundColor Green
}

if (-not (Test-Path (Join-Path $venv "Scripts\python.exe"))) {
    Write-Host "[INFO] Creating dedicated virtual environment $venv ..." -ForegroundColor Cyan
    python -m venv $venv
}
$py = Join-Path $venv "Scripts\python.exe"
& $py -m pip install --upgrade pip wheel setuptools --quiet

Write-Host "[INFO] Installing PyTorch ($TorchIndex)..." -ForegroundColor Cyan
& $py -m pip install torch torchvision --index-url $TorchIndex

Write-Host "[INFO] Installing sd-scripts requirements..." -ForegroundColor Cyan
Push-Location $scripts
& $py -m pip install -r requirements.txt
& $py -m pip install bitsandbytes prodigyopt lion-pytorch
Pop-Location

Write-Host "[INFO] Verifying..." -ForegroundColor Cyan
Push-Location $scripts
& $py -c "import torch, toml, voluptuous, imagesize, library.train_util; print('  [OK] kohya importable | torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
Pop-Location

# Register with the studio (user_settings.json)
$settingsFile = Join-Path $ScriptDir "user_settings.json"
$data = @{}
if (Test-Path $settingsFile) { $data = Get-Content $settingsFile -Raw | ConvertFrom-Json }
$obj = @{}
if ($data) { $data.PSObject.Properties | ForEach-Object { $obj[$_.Name] = $_.Value } }
$obj["KOHYA_ROOT"] = (Resolve-Path $scripts).Path
$obj["KOHYA_PYTHON"] = (Resolve-Path $py).Path
[System.IO.File]::WriteAllText($settingsFile, ($obj | ConvertTo-Json -Depth 4), (New-Object System.Text.UTF8Encoding $false))  # no BOM

Write-Host ""
Write-Host "  kohya ready. Settings updated:" -ForegroundColor Green
Write-Host "    KOHYA_ROOT   = $scripts"
Write-Host "    KOHYA_PYTHON = $py"
Write-Host "  Put flux1-dev.safetensors in <models>/unet, clip_l + t5xxl in <models>/clip (or text_encoders), ae.safetensors in <models>/vae." -ForegroundColor Yellow
Write-Host "  Restart the studio; FLUX.1 will show as trainable." -ForegroundColor Yellow
