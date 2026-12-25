# Geekatplay LoRA Maker - PowerShell launcher
# Geekatplay Studio - Vladimir Chopine
# Repository: https://github.com/GeekatplayStudio/LoraMaker.git
#
#   powershell -ExecutionPolicy Bypass -File start.ps1 [-Port 7861] [-HostAddress 0.0.0.0] [-NoBrowser] [-Reload]

[CmdletBinding()]
param(
    [string]$HostAddress = "",
    [int]$Port = 0,
    [switch]$NoBrowser,
    [switch]$Reload,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $Here
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  Geekatplay LoRA Maker" -ForegroundColor Yellow
Write-Host "  Video - dataset - captions - real LoRA training - A/B test" -ForegroundColor White
Write-Host "  Vladimir Chopine (Geekatplay Studio)" -ForegroundColor Gray
Write-Host "==============================================================" -ForegroundColor Cyan

$py = Join-Path $Here "venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $py)) {
    Write-Host "[ERROR] The studio is not installed yet (no venv folder). Run install.bat first." -ForegroundColor Red
    exit 1
}
& $py -c "import uvicorn, fastapi, torch" *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[ERROR] The Python environment is incomplete or damaged. Run install.bat; it repairs it." -ForegroundColor Red
    & $py (Join-Path $Here "scripts\check_install.py") --skip-app
    exit 1
}

$argsList = @((Join-Path $Here "run_app.py"))
if ($HostAddress) { $argsList += @("--host", $HostAddress) }
if ($Port -gt 0) { $argsList += @("--port", "$Port") }
if ($NoBrowser) { $argsList += "--no-browser" }
if ($Reload) { $argsList += "--reload" }
if ($ExtraArgs) { $argsList += $ExtraArgs }

Write-Host "[INFO] Starting the studio. Press CTRL+C in this window to stop it.`n" -ForegroundColor Gray
& $py @argsList
exit $LASTEXITCODE
