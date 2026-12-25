# Geekatplay LoRA Maker - optional kohya sd-scripts environment (FLUX.1 / SD3 LoRA training)
#
# Double-click install_kohya.bat, or run:   powershell -ExecutionPolicy Bypass -File install_kohya.ps1
#
# Puts kohya-ss/sd-scripts (sd3 branch) in .\external\sd-scripts with its own environment in
# .\external\kohya_venv, so its pinned package versions never touch the studio's environment, and
# registers both in user_settings.json.  Safe to run again: it repairs and updates what is there.
#
#   -Root D:\kohya           install somewhere else
#   -Torch cu126|cu130|cpu   use this PyTorch build instead of detecting it
#   -TorchIndex <url>        use this PyTorch package index (overrides -Torch)
#   -Branch sd3 / -Ref <tag> which version of sd-scripts to fetch
#   -Update                  fetch the newest sd-scripts into an existing checkout
#   -Python C:\...\python.exe   -Recreate   -InstallPython     as in install.ps1

[CmdletBinding()]
param(
    [string]$Root = "",
    [string]$Branch = "sd3",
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
Write-Host "  kohya sd-scripts installer (FLUX.1 / SD3 training)" -ForegroundColor Yellow
Write-Host "==============================================================" -ForegroundColor Cyan

$constraints = $null
try {
    Start-InstallLog (Join-Path $Here "install_kohya.log") "kohya sd-scripts install"
    New-Item -ItemType Directory -Force -Path $Root | Out-Null
    $Root = (Resolve-Path -LiteralPath $Root).Path
    $scripts = Join-Path $Root "sd-scripts"
    $venv = Join-Path $Root "kohya_venv"
    Test-Machine -Dir $Root -NeedGb 12
    Assert-NotRunning $venv "A training run"

    Initialize-Checkout -Url "https://github.com/kohya-ss/sd-scripts.git" -Dir $scripts -Marker "library\train_util.py" -Branch $Branch -Ref $Ref -Update:$Update

    # sd-scripts' pinned packages have no builds for Python 3.13 yet
    $py = Initialize-Venv -Dir $venv -Preferred @(12, 11, 10) -Explicit $Python -Recreate:$Recreate -InstallPython:$InstallPython -For "kohya sd-scripts"

    if ($TorchIndex) {
        Write-Info "Installing PyTorch from $TorchIndex"
        [void](Invoke-Pip $py @("install", "--upgrade", "torch", "torchvision", "--index-url", $TorchIndex) "Installing PyTorch")
    } else {
        [void](Install-TorchForMachine -Python $py -Requested $Torch)
    }
    $constraints = New-TorchConstraints $py
    $before = Get-InstalledTorchBuild $py

    Write-Info "Installing the sd-scripts packages"
    # requirements.txt ends with "-e .", so pip has to run inside the checkout
    $pipArgs = @("-m", "pip", "install", "-r", "requirements.txt", "-c", $constraints, "--disable-pip-version-check", "--retries", "5", "--timeout", "30")
    $code = Invoke-Native $py $pipArgs -WorkingDirectory $scripts
    if ($code -ne 0) { Start-Sleep -Seconds 5; $code = Invoke-Native $py $pipArgs -WorkingDirectory $scripts }
    if ($code -ne 0) { Stop-Install "Installing the sd-scripts packages failed (pip exit code $code). The lines above show the reason." }
    if (-not (Invoke-Pip $py @("install", "bitsandbytes", "prodigyopt", "lion-pytorch", "-c", $constraints) "Installing the optional optimizers" -Optional)) {
        Write-Warn "The optional optimizers (bitsandbytes, prodigyopt, lion-pytorch) could not be installed. AdamW still works."
    }
    $after = Get-InstalledTorchBuild $py
    if ($after -ne $before) { Stop-Install "PyTorch changed from build '$before' to '$after' while the packages were installed. Please report this with install_kohya.log." }

    Write-Info "Checking the environment"
    $check = "import torch, toml, voluptuous, imagesize, library.train_util; print('  [ OK ] sd-scripts imports | torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
    $code = Invoke-Native $py @("-c", $check) -WorkingDirectory $scripts
    if ($code -ne 0) { Stop-Install "sd-scripts cannot be imported in its environment (see the error above)." }

    Set-StudioSettings -File (Join-Path $Here "user_settings.json") -Values @{ KOHYA_ROOT = $scripts; KOHYA_PYTHON = $py }

    Write-Summary "kohya sd-scripts is ready and registered with the studio."
    Write-Host "    KOHYA_ROOT   = $scripts"
    Write-Host "    KOHYA_PYTHON = $py"
    Write-Host "  FLUX.1 needs: flux1-dev.safetensors in <models>\unet (or diffusion_models), clip_l + t5xxl in" -ForegroundColor Yellow
    Write-Host "  <models>\clip (or text_encoders), ae.safetensors in <models>\vae." -ForegroundColor Yellow
    Write-Host "  Restart the studio; FLUX.1 and SD3 then show as trainable." -ForegroundColor Yellow
    exit 0
} catch {
    Write-Host ""
    Write-Err $_.Exception.Message
    Write-Log ($_ | Out-String)
    Write-Host "  The studio itself is not affected. Fix the cause above and run this installer again." -ForegroundColor Yellow
    Write-Host "  Help: docs\INSTALL.md   Log: $Here\install_kohya.log" -ForegroundColor Yellow
    exit 1
} finally {
    if ($constraints -and (Test-Path -LiteralPath $constraints)) { Remove-Item -LiteralPath $constraints -Force -ErrorAction SilentlyContinue }
}
