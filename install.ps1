# Geekatplay LoRA Maker - installer (Windows)
# Geekatplay Studio - Vladimir Chopine
# Repository: https://github.com/GeekatplayStudio/LoraMaker.git
#
# Double-click install.bat, or run:   powershell -ExecutionPolicy Bypass -File install.ps1
#
# Safe to run as often as you like.  It creates .\venv when it is missing, rebuilds it when it is
# broken, installs the PyTorch build that fits the graphics card, installs or updates the packages
# in requirements.txt and then checks that everything really works.
#
#   -Torch cu126|cu130|cpu   use this PyTorch build instead of detecting it
#   -Python C:\...\python.exe   build the environment from this Python
#   -Recreate                delete .\venv and build it again from nothing
#   -InstallPython           install Python 3.12 with winget without asking, when no Python is found
#   -NoLaunch                (read by install.bat) do not offer to start the studio afterwards

[CmdletBinding()]
param(
    [ValidateSet("auto", "cu126", "cu130", "cpu")]
    [string]$Torch = "auto",
    [string]$Python = "",
    [switch]$Recreate,
    [switch]$InstallPython,
    [switch]$NoLaunch
)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
. (Join-Path $Here "scripts\install_common.ps1")
Set-Location -LiteralPath $Here

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  Geekatplay LoRA Maker - installation" -ForegroundColor Yellow
Write-Host "  Geekatplay Studio - Vladimir Chopine" -ForegroundColor White
Write-Host "  https://github.com/GeekatplayStudio/LoraMaker.git" -ForegroundColor Gray
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host ""

$constraints = $null
try {
    Start-InstallLog (Join-Path $Here "install.log") "Geekatplay LoRA Maker install"
    Write-Log "PowerShell $($PSVersionTable.PSVersion) | $([Environment]::OSVersion.VersionString) | folder $Here"
    if (-not (Test-Path -LiteralPath (Join-Path $Here "requirements.txt"))) { Stop-Install "requirements.txt is missing next to install.ps1. Download the whole project (git clone, or the ZIP from GitHub unpacked completely)." }

    $needGb = 12; if ($Torch -eq "cpu") { $needGb = 4 }
    Test-Machine -Dir $Here -NeedGb $needGb

    $venv = Join-Path $Here "venv"
    Assert-NotRunning $venv "The studio"

    # 1. environment (Python 3.12 preferred: it is what the project is tested on)
    $py = Initialize-Venv -Dir $venv -Preferred @(12, 11, 13, 10) -Explicit $Python -Recreate:$Recreate -InstallPython:$InstallPython

    # 2. PyTorch
    $build = Install-TorchForMachine -Python $py -Requested $Torch

    # 3. everything else, with PyTorch pinned so that pip cannot swap it for the CPU wheel on PyPI
    $constraints = New-TorchConstraints $py
    Write-Info "Installing and updating the studio packages (requirements.txt)"
    [void](Invoke-Pip $py @("install", "--upgrade", "-r", (Join-Path $Here "requirements.txt"), "-c", $constraints) "Installing the studio packages")

    $still = Get-InstalledTorchBuild $py
    if ($still -ne $build) { Stop-Install "PyTorch changed from build '$build' to '$still' while the packages were installed. Please report this with install.log." }

    # 4. proof
    Write-Info "Checking the environment"
    $code = Invoke-Native $py @((Join-Path $Here "scripts\check_install.py"), "--expect-build", $build)
    if ($code -ne 0) { Stop-Install "The environment check found problems (listed above)." }

    $conflicts = Get-NativeOutput $py @("-m", "pip", "check", "--disable-pip-version-check")
    if ($conflicts.Code -ne 0) {
        Write-Log $conflicts.Text
        Write-Warn "pip reports version conflicts between packages (details in install.log). The check above passed, so the studio should still work."
    }

    Write-Summary "Geekatplay LoRA Maker is installed.  Start it with start.bat"
    Write-Host "  Optional trainers:" -ForegroundColor Gray
    Write-Host "    install_musubi.bat   Z-Image, Qwen-Image, Wan, MiniMax-H3, HunyuanVideo" -ForegroundColor Gray
    Write-Host "    install_kohya.bat    FLUX.1, SD3" -ForegroundColor Gray
    Write-Host ""
    exit 0
} catch {
    Write-Host ""
    Write-Err $_.Exception.Message
    Write-Log ($_ | Out-String)
    Write-Host "  Nothing outside this folder was changed. Fix the cause above and run the installer again;" -ForegroundColor Yellow
    Write-Host "  it continues where it stopped. Help: docs\INSTALL.md   Log: $Here\install.log" -ForegroundColor Yellow
    exit 1
} finally {
    if ($constraints -and (Test-Path -LiteralPath $constraints)) { Remove-Item -LiteralPath $constraints -Force -ErrorAction SilentlyContinue }
}
