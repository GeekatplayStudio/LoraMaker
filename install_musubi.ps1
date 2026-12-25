# Geekatplay LoRA Maker - optional musubi-tuner environment
# (Z-Image, Qwen-Image, Wan 2.1 / 2.2, MiniMax-H3, HunyuanVideo LoRA training)
#
# Double-click install_musubi.bat, or run:   powershell -ExecutionPolicy Bypass -File install_musubi.ps1
#
# Puts kohya-ss/musubi-tuner in .\external\musubi-tuner with its own environment in
# .\external\musubi_venv, so its pinned package versions never touch the studio's environment, and
# registers both in user_settings.json.  Safe to run again: it repairs and updates what is there.
#
#   -Root D:\musubi          install somewhere else
#   -Torch cu126|cu130|cpu   use this PyTorch build instead of detecting it
#   -TorchIndex <url>        use this PyTorch package index (overrides -Torch)
#   -Ref v0.3.6              fetch this release instead of the newest version
#   -Update                  fetch the newest musubi-tuner into an existing checkout
#   -Python C:\...\python.exe   -Recreate   -InstallPython     as in install.ps1

[CmdletBinding()]
param(
    [string]$Root = "",
    [string]$Ref = "",
    [ValidateSet("auto", "cu126", "cu130", "cpu")]
    [string]$Torch = "auto",
    [string]$TorchIndex = "",
    [string]$Python = "",
    [switch]$Update,
    [switch]$Recreate,
    [switch]$InstallPython
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $Here "scripts\install_common.ps1")
if (-not $Root) { $Root = Join-Path $Here "external" }

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  musubi-tuner installer (Z-Image / Qwen-Image / Wan / MiniMax-H3 / HunyuanVideo)" -ForegroundColor Yellow
Write-Host "==============================================================" -ForegroundColor Cyan

$constraints = $null
try {
    Start-InstallLog (Join-Path $Here "install_musubi.log") "musubi-tuner install"
    New-Item -ItemType Directory -Force -Path $Root | Out-Null
    $Root = (Resolve-Path -LiteralPath $Root).Path
    $repo = Join-Path $Root "musubi-tuner"
    $venv = Join-Path $Root "musubi_venv"
    Test-Machine -Dir $Root -NeedGb 12
    Assert-NotRunning $venv "A training run"

    Initialize-Checkout -Url "https://github.com/kohya-ss/musubi-tuner.git" -Dir $repo -Marker "src\musubi_tuner" -Ref $Ref -Update:$Update

    # musubi-tuner's pinned packages have no builds for Python 3.13 yet
    $py = Initialize-Venv -Dir $venv -Preferred @(12, 11, 10) -Explicit $Python -Recreate:$Recreate -InstallPython:$InstallPython -For "musubi-tuner"

    if ($TorchIndex) {
        Write-Info "Installing PyTorch from $TorchIndex"
        [void](Invoke-Pip $py @("install", "--upgrade", "torch", "torchvision", "--index-url", $TorchIndex) "Installing PyTorch")
    } else {
        [void](Install-TorchForMachine -Python $py -Requested $Torch)
    }
    $constraints = New-TorchConstraints $py
    $before = Get-InstalledTorchBuild $py

    Write-Info "Installing musubi-tuner and its packages"
    [void](Invoke-Pip $py @("install", "-e", $repo, "-c", $constraints) "Installing musubi-tuner")
    if (-not (Invoke-Pip $py @("install", "bitsandbytes", "prodigyopt", "-c", $constraints) "Installing the optional optimizers" -Optional)) {
        Write-Warn "The optional optimizers (bitsandbytes, prodigyopt) could not be installed. AdamW still works."
    }
    # fused INT8 kernels for MiniMax-H3; everything else works without it
    if (-not (Invoke-Pip $py @("install", "triton-windows", "-c", $constraints, "--quiet") "Installing triton-windows" -Optional)) {
        Write-Log "triton-windows was not installed (optional)"
    }
    $after = Get-InstalledTorchBuild $py
    if ($after -ne $before) { Stop-Install "PyTorch changed from build '$before' to '$after' while the packages were installed. Please report this with install_musubi.log." }

    Write-Info "Checking the environment"
    $check = "import torch, accelerate, safetensors, toml, musubi_tuner; print('  [ OK ] musubi-tuner imports | torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
    $code = Invoke-Native $py @("-c", $check) -WorkingDirectory $repo
    if ($code -ne 0) { Stop-Install "musubi-tuner cannot be imported in its environment (see the error above)." }

    Set-StudioSettings -File (Join-Path $Here "user_settings.json") -Values @{ MUSUBI_ROOT = $repo; MUSUBI_PYTHON = $py }

    Write-Summary "musubi-tuner is ready and registered with the studio."
    Write-Host "    MUSUBI_ROOT   = $repo"
    Write-Host "    MUSUBI_PYTHON = $py"
    Write-Host "  Model files (ComfyUI folder layout, bf16 / fp16; fp8_scaled files cannot be trained):" -ForegroundColor Yellow
    Write-Host "    Z-Image:    diffusion_models\z_image_bf16 + text_encoders\qwen_3_4b + vae\ae"
    Write-Host "    Qwen-Image: diffusion_models\qwen_image_bf16 + text_encoders\qwen_2.5_vl_7b + vae\qwen_image_vae"
    Write-Host "    Wan 2.1:    diffusion_models\wan2.1_t2v_1.3B_bf16 (or 14B) + text_encoders\umt5-xxl-enc-bf16 + vae\wan_2.1_vae"
    Write-Host "    MiniMax-H3: diffusion_models\minimax_h3_fl2va_pruned_int8_convrot + text_encoders\qwen3vl_32b_minimax_h3_int8_convrot + vae\minimax_h3_{video,audio}_vae"
    Write-Host "  Restart the studio; these models then show as trainable." -ForegroundColor Yellow
    exit 0
} catch {
    Write-Host ""
    Write-Err $_.Exception.Message
    Write-Log ($_ | Out-String)
    Write-Host "  The studio itself is not affected. Fix the cause above and run this installer again." -ForegroundColor Yellow
    Write-Host "  Help: docs\INSTALL.md   Log: $Here\install_musubi.log" -ForegroundColor Yellow
    exit 1
} finally {
    if ($constraints -and (Test-Path -LiteralPath $constraints)) { Remove-Item -LiteralPath $constraints -Force -ErrorAction SilentlyContinue }
}
