# Geekatplay LoRA Maker - optional musubi-tuner environment
# Needed for: Z-Image, Qwen-Image, Wan 2.1 / 2.2, MiniMax-H3 (Hailuo 3), HunyuanVideo LoRA training.
# Clones kohya-ss/musubi-tuner into .\external\musubi-tuner with its own virtual environment
# (.\external\musubi_venv) so its pinned dependencies never conflict with the studio's environment.
#
# Usage:  .\install_musubi.ps1                       (cu126 PyTorch, RTX 20xx-40xx)
#         .\install_musubi.ps1 -TorchIndex https://download.pytorch.org/whl/cu130   (RTX 50xx / driver 580+)
#         .\install_musubi.ps1 -Root D:\musubi

[CmdletBinding()]
param(
    [string]$Root = "",
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu126"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Root) { $Root = Join-Path $ScriptDir "external" }

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  musubi-tuner installer (Z-Image / Qwen-Image / Wan / MiniMax-H3 / HunyuanVideo)" -ForegroundColor Yellow
Write-Host "==============================================================" -ForegroundColor Cyan

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Write-Host "[ERROR] git is required (https://git-scm.com)." -ForegroundColor Red; exit 1 }
$py = $null
foreach ($cand in @("python3.12", "python3.11", "python3.10", "python")) {
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if ($cmd) {
        $ok = & $cmd.Source -c "import sys; print(sys.version_info >= (3, 10) and sys.version_info < (3, 13))"
        if ($ok.Trim() -eq "True") { $py = $cmd.Source; break }
    }
}
if (-not $py) {
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) { foreach ($v in @("3.12", "3.11", "3.10")) { $p = & py "-$v" -c "import sys; print(sys.executable)" 2>$null; if ($p) { $py = $p.Trim(); break } } }
}
if (-not $py) { Write-Host "[ERROR] musubi-tuner needs Python 3.10 - 3.12 (3.13 is not supported by its dependencies)." -ForegroundColor Red; exit 1 }
Write-Host "[INFO] Using $py" -ForegroundColor Green

New-Item -ItemType Directory -Force -Path $Root | Out-Null
$repo = Join-Path $Root "musubi-tuner"
$venv = Join-Path $Root "musubi_venv"

if (-not (Test-Path (Join-Path $repo "src\musubi_tuner"))) {
    Write-Host "[INFO] Cloning kohya-ss/musubi-tuner..." -ForegroundColor Cyan
    git clone --depth 1 https://github.com/kohya-ss/musubi-tuner.git $repo
} else {
    Write-Host "[INFO] musubi-tuner already present at $repo (git pull to update)" -ForegroundColor Green
}

$vpy = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $vpy)) {
    Write-Host "[INFO] Creating virtual environment $venv ..." -ForegroundColor Cyan
    & $py -m venv $venv
}
& $vpy -m pip install --upgrade pip wheel setuptools --quiet
Write-Host "[INFO] Installing PyTorch ($TorchIndex)..." -ForegroundColor Cyan
& $vpy -m pip install --upgrade torch torchvision --index-url $TorchIndex
Write-Host "[INFO] Installing musubi-tuner (editable) + bitsandbytes + prodigyopt..." -ForegroundColor Cyan
& $vpy -m pip install -e $repo
& $vpy -m pip install bitsandbytes prodigyopt
& $vpy -m pip install triton-windows 2>$null | Out-Null   # fused INT8 kernels for MiniMax-H3 (optional)

Write-Host "[INFO] Verifying..." -ForegroundColor Cyan
Push-Location $repo
& $vpy -c "import torch, accelerate, safetensors, toml, musubi_tuner; print('  [OK] musubi-tuner importable | torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
$code = $LASTEXITCODE
Pop-Location
if ($code -ne 0) { Write-Host "[ERROR] musubi-tuner verification failed." -ForegroundColor Red; exit 1 }

# Register with the studio (user_settings.json)
$settingsFile = Join-Path $ScriptDir "user_settings.json"
$obj = @{}
if (Test-Path $settingsFile) {
    $data = Get-Content $settingsFile -Raw | ConvertFrom-Json
    if ($data) { $data.PSObject.Properties | ForEach-Object { $obj[$_.Name] = $_.Value } }
}
$obj["MUSUBI_ROOT"] = (Resolve-Path $repo).Path
$obj["MUSUBI_PYTHON"] = (Resolve-Path $vpy).Path
[System.IO.File]::WriteAllText($settingsFile, ($obj | ConvertTo-Json -Depth 4), (New-Object System.Text.UTF8Encoding $false))  # no BOM

Write-Host ""
Write-Host "  musubi-tuner ready. Settings updated:" -ForegroundColor Green
Write-Host "    MUSUBI_ROOT   = $repo"
Write-Host "    MUSUBI_PYTHON = $vpy"
Write-Host "  Model files (ComfyUI layout, bf16/fp16 - fp8_scaled is rejected by the trainer):" -ForegroundColor Yellow
Write-Host "    Z-Image:    diffusion_models/z_image_bf16.safetensors + text_encoders/qwen_3_4b.safetensors + vae/ae.safetensors"
Write-Host "    Qwen-Image: diffusion_models/qwen_image_bf16.safetensors + text_encoders/qwen_2.5_vl_7b.safetensors + vae/qwen_image_vae.safetensors"
Write-Host "    Wan 2.1:    diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors (or 14B) + text_encoders/umt5-xxl-enc-bf16.safetensors + vae/wan_2.1_vae.safetensors"
Write-Host "    MiniMax-H3: diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors + text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors + vae/minimax_h3_{video,audio}_vae"
Write-Host "  Restart the studio; the architectures will show as trainable." -ForegroundColor Yellow
