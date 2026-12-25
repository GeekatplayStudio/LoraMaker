# Geekatplay LoRA Maker - shared helpers for install.ps1, install_kohya.ps1 and install_musubi.ps1.
# Dot-sourced, never run on its own.  Plain ASCII and Windows PowerShell 5.1 syntax on purpose:
# 5.1 is what every Windows 10 / 11 machine has.
#
# Rules the helpers follow:
#   * a failed native command (pip, git, python) is always noticed - PowerShell does not do that itself
#   * stderr of a native command is never redirected inside PowerShell, because 5.1 turns it into a
#     terminating error when $ErrorActionPreference is "Stop"
#   * Python snippets passed with -c use single quotes only (5.1 drops double quotes in native arguments)

$script:InstallLog = $null
$script:Warnings = New-Object System.Collections.Generic.List[string]

function Write-Log([string]$Text) {
    if ($script:InstallLog) {
        try { [System.IO.File]::AppendAllText($script:InstallLog, $Text + "`r`n", (New-Object System.Text.UTF8Encoding $false)) } catch { }
    }
}
function Write-Info([string]$Text) { Write-Host "[INFO] $Text" -ForegroundColor Cyan; Write-Log "[INFO] $Text" }
function Write-Ok([string]$Text) { Write-Host "[ OK ] $Text" -ForegroundColor Green; Write-Log "[ OK ] $Text" }
function Write-Warn([string]$Text) { Write-Host "[WARN] $Text" -ForegroundColor Yellow; Write-Log "[WARN] $Text"; $script:Warnings.Add($Text) }
function Write-Err([string]$Text) { Write-Host "[ERROR] $Text" -ForegroundColor Red; Write-Log "[ERROR] $Text" }

function Start-InstallLog([string]$Path, [string]$Title) {
    $script:InstallLog = $Path
    try {
        [System.IO.File]::WriteAllText($Path, "$Title - $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')`r`n", (New-Object System.Text.UTF8Encoding $false))
    } catch {
        $script:InstallLog = $null
        Write-Host "[WARN] Cannot write the log file ${Path}: $($_.Exception.Message)" -ForegroundColor Yellow
    }
}

# Stops the script with a message; the caller's try/catch prints it and exits 1.
function Stop-Install([string]$Message) { throw [System.InvalidOperationException]::new($Message) }

# Quotes one argument the way the Windows C runtime parses a command line.
function ConvertTo-NativeArgument([string]$Value) {
    if ($Value -ne "" -and $Value -notmatch '[\s"]') { return $Value }
    $v = $Value -replace '(\\*)"', '$1$1\"'
    $v = $v -replace '(\\+)$', '$1$1'
    return '"' + $v + '"'
}

# Runs a program attached to this console (pip keeps its progress bar) and returns the exit code.
function Invoke-Native {
    param([Parameter(Mandatory = $true)][string]$Exe, [string[]]$Arguments = @(), [string]$WorkingDirectory = "")
    Write-Log ("> " + $Exe + " " + ($Arguments -join " "))
    $line = ($Arguments | ForEach-Object { ConvertTo-NativeArgument $_ }) -join " "
    $code = 9009
    try {
        $sp = @{ FilePath = $Exe; NoNewWindow = $true; PassThru = $true }
        if ($line) { $sp["ArgumentList"] = $line }
        if ($WorkingDirectory) { $sp["WorkingDirectory"] = $WorkingDirectory }
        $proc = Start-Process @sp
        $null = $proc.Handle          # keeps the exit code readable after the process ends
        $proc.WaitForExit()
        $code = $proc.ExitCode
    } catch {
        Write-Log "  could not start: $($_.Exception.Message)"
    }
    Write-Log "  exit code $code"
    return $code
}

# Runs a program quietly and returns @{ Code; Text } with stdout and stderr together.
# Started through .NET with our own quoting: PowerShell 5.1's "&" mangles empty arguments and
# arguments that end in a backslash, and turns stderr into errors.
function Get-NativeOutput {
    param([Parameter(Mandatory = $true)][string]$Exe, [string[]]$Arguments = @(), [string]$WorkingDirectory = "")
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $Exe
        $psi.Arguments = ($Arguments | ForEach-Object { ConvertTo-NativeArgument $_ }) -join " "
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        if ($WorkingDirectory) { $psi.WorkingDirectory = $WorkingDirectory }
        $proc = [System.Diagnostics.Process]::Start($psi)
        $errTask = $proc.StandardError.ReadToEndAsync()      # read both streams, or a full pipe blocks the program
        $out = $proc.StandardOutput.ReadToEnd()
        $proc.WaitForExit()
        $text = ($out + "`n" + $errTask.Result) -replace "`r", ""
        return @{ Code = $proc.ExitCode; Text = $text.Trim() }
    } catch {
        return @{ Code = 9009; Text = "$($_.Exception.Message)" }
    }
}

# pip with a log, retries for flaky connections and one repeat of the whole command.
function Invoke-Pip {
    param([Parameter(Mandatory = $true)][string]$Python, [Parameter(Mandatory = $true)][string[]]$Arguments, [string]$What = "pip", [switch]$Optional)
    $full = @("-m", "pip") + $Arguments + @("--disable-pip-version-check", "--retries", "5", "--timeout", "30")
    if ($script:InstallLog) { $full += @("--log", ($script:InstallLog -replace "\.log$", ".pip.log")) }
    $code = Invoke-Native $Python $full
    if ($code -ne 0 -and -not $Optional) {
        Write-Warn "$What failed (exit code $code). Trying once more in 5 seconds..."
        Start-Sleep -Seconds 5
        $code = Invoke-Native $Python $full
    }
    if ($code -ne 0) {
        if ($Optional) { return $false }
        Stop-Install "$What failed (pip exit code $code). The lines above show the reason. Usual causes: no internet connection, a proxy or antivirus blocking downloads, or a full disk."
    }
    return $true
}

# ---------------------------------------------------------------- Python discovery

$script:PyProbe = "import sys, struct, venv; print('PYOK|%d|%d|%d|%d|%s' % (sys.version_info[0], sys.version_info[1], sys.version_info[2], struct.calcsize('P') * 8, sys.executable))"

# Returns @{ Path; Minor; Version } when $Exe is a usable 64-bit Python 3.$MinMinor - 3.$MaxMinor, else $null.
function Test-PythonExe {
    param([string]$Exe, [int]$MinMinor, [int]$MaxMinor, [string[]]$PrefixArgs = @())
    if (-not $Exe) { return $null }
    $r = Get-NativeOutput $Exe ($PrefixArgs + @("-c", $script:PyProbe))
    if ($r.Code -ne 0) { return $null }
    $line = ($r.Text -split "`n" | Where-Object { $_ -like "PYOK|*" } | Select-Object -Last 1)
    if (-not $line) { return $null }
    $p = $line.Trim().Split("|")
    if ($p.Count -lt 6) { return $null }
    if ([int]$p[1] -ne 3 -or [int]$p[4] -ne 64) { return $null }
    $minor = [int]$p[2]
    if ($minor -lt $MinMinor -or $minor -gt $MaxMinor) { return $null }
    return @{ Path = $p[5]; Minor = $minor; Version = "3.$minor.$($p[3])" }
}

# Finds the best installed Python.  $Preferred lists minor versions, best first (for example 12, 11, 13, 10).
# $Exclude is a folder whose interpreters must not be used (the environment that is being rebuilt).
function Find-Python {
    param([int[]]$Preferred, [string]$Explicit = "", [string]$Exclude = "")
    $min = ($Preferred | Measure-Object -Minimum).Minimum
    $max = ($Preferred | Measure-Object -Maximum).Maximum
    if ($Explicit) {
        $hit = Test-PythonExe $Explicit $min $max
        if (-not $hit) { Stop-Install "-Python '$Explicit' is not a working 64-bit Python 3.$min - 3.$max." }
        return $hit
    }
    $found = @()
    $seen = @{}
    $add = {
        param($hit)
        if (-not $hit) { return }
        $key = $hit.Path.ToLowerInvariant()
        if ($seen.ContainsKey($key)) { return }
        if ($Exclude -and $key.StartsWith($Exclude.ToLowerInvariant().TrimEnd("\") + "\")) { return }
        $seen[$key] = $true
        $script:__found += , $hit
    }
    $script:__found = @()
    # 1. the py launcher knows every python.org installation, whatever PATH says
    $launcher = Get-Command py -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($launcher) { foreach ($m in $Preferred) { & $add (Test-PythonExe $launcher.Source $min $max @("-3.$m")) } }
    # 2. PATH (the Microsoft Store placeholder fails the test and is skipped)
    $names = @("python", "python3") + ($Preferred | ForEach-Object { "python3.$_" })
    foreach ($n in $names) {
        foreach ($cmd in @(Get-Command $n -CommandType Application -All -ErrorAction SilentlyContinue)) { & $add (Test-PythonExe $cmd.Source $min $max) }
    }
    # 3. the usual install folders
    foreach ($m in $Preferred) {
        foreach ($base in @("$env:LOCALAPPDATA\Programs\Python\Python3$m", "$env:ProgramFiles\Python3$m", "$env:SystemDrive\Python3$m")) {
            $exe = Join-Path $base "python.exe"
            if (Test-Path -LiteralPath $exe) { & $add (Test-PythonExe $exe $min $max) }
        }
    }
    # 4. interpreters managed by uv
    $uv = Get-Command uv -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($uv) {
        foreach ($m in $Preferred) {
            $r = Get-NativeOutput $uv.Source @("python", "find", "3.$m")
            if ($r.Code -eq 0) {
                $exe = ($r.Text -split "`n" | Select-Object -Last 1).Trim()
                if ($exe -and (Test-Path -LiteralPath $exe)) { & $add (Test-PythonExe $exe $min $max) }
            }
        }
    }
    $found = $script:__found
    foreach ($m in $Preferred) {
        $hit = $found | Where-Object { $_.Minor -eq $m } | Select-Object -First 1
        if ($hit) { return $hit }
    }
    return $null
}

# Find-Python, and when nothing fits: offer to install Python 3.12 with winget, else explain.
function Get-PythonOrStop {
    param([int[]]$Preferred, [string]$Explicit = "", [string]$Exclude = "", [switch]$InstallPython, [string]$For = "the studio")
    $min = ($Preferred | Measure-Object -Minimum).Minimum
    $max = ($Preferred | Measure-Object -Maximum).Maximum
    $hit = Find-Python -Preferred $Preferred -Explicit $Explicit -Exclude $Exclude
    if ($hit) { return $hit }
    Write-Warn "No 64-bit Python 3.$min - 3.$max was found (needed for $For)."
    $winget = Get-Command winget -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    $go = [bool]$InstallPython
    if ($winget -and -not $go) {
        $interactive = $true
        try { $interactive = -not [Console]::IsInputRedirected } catch { }
        if ($interactive) {
            $answer = Read-Host "Install Python 3.12 now with winget (from python.org, for your user only)? (Y/N) [Y]"
            $go = ($answer -eq "" -or $answer -match "^[Yy]")
        }
    }
    if ($winget -and $go) {
        Write-Info "Installing Python 3.12 with winget..."
        $code = Invoke-Native $winget.Source @("install", "--id", "Python.Python.3.12", "-e", "--scope", "user", "--accept-package-agreements", "--accept-source-agreements")
        if ($code -ne 0) { Write-Warn "winget returned exit code $code." }
        $hit = Find-Python -Preferred $Preferred -Exclude $Exclude
        if ($hit) { return $hit }
    }
    Stop-Install ("Python 3.$min - 3.$max (64-bit) is required. Install Python 3.12 from https://www.python.org/downloads/ " +
        "(tick 'Add python.exe to PATH'), then run this installer again. " +
        "If Python is installed somewhere unusual, pass it: -Python C:\path\to\python.exe")
}

# ---------------------------------------------------------------- virtual environments

# "missing", "ok", or "broken: <reason>"
function Test-Venv {
    param([string]$Dir, [int]$MinMinor, [int]$MaxMinor)
    $exe = Join-Path $Dir "Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $Dir)) { return "missing" }
    if (-not (Test-Path -LiteralPath $exe)) {
        if (@(Get-ChildItem -LiteralPath $Dir -Force -ErrorAction SilentlyContinue).Count -eq 0) { return "missing" }
        return "broken: no Scripts\python.exe inside"
    }
    $r = Get-NativeOutput $exe @("-c", $script:PyProbe)
    $line = ($r.Text -split "`n" | Where-Object { $_ -like "PYOK|*" } | Select-Object -Last 1)
    if ($r.Code -ne 0 -or -not $line) { return "broken: its python.exe does not start (the Python it was made from was removed or moved)" }
    $p = $line.Trim().Split("|")
    $minor = [int]$p[2]
    if ([int]$p[4] -ne 64) { return "broken: it uses 32-bit Python" }
    if ($minor -lt $MinMinor -or $minor -gt $MaxMinor) { return "broken: it uses Python 3.$minor, but 3.$MinMinor - 3.$MaxMinor is needed" }
    return "ok"
}

# Programs still running from inside a folder (an open studio or a training run locks its files).
function Get-ProcessesIn([string]$Dir) {
    $prefix = $Dir.TrimEnd("\") + "\"
    try {
        return @(Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($prefix, [System.StringComparison]::OrdinalIgnoreCase) })
    } catch { return @() }
}

function Assert-NotRunning([string]$Dir, [string]$What) {
    $procs = @(Get-ProcessesIn $Dir)
    if ($procs.Count -eq 0) { return }
    $studio = $false
    $lines = @()
    foreach ($p in $procs) {
        $cl = "$($p.CommandLine)"
        if ($cl -match "run_app\.py|uvicorn|lora_trainer_worker|train_network|musubi") { $studio = $true }
        if ($cl.Length -gt 160) { $cl = $cl.Substring(0, 160) + "..." }
        $lines += "    PID $($p.ProcessId): $cl"
    }
    $who = "Another program is"
    $fix = "Close it (Task Manager > Details shows the PID), then run the installer again."
    if ($studio) { $who = "$What is"; $fix = "Close the studio window (and stop any training), then run the installer again." }
    Stop-Install ("$who still using the environment $Dir, so its files cannot be changed:`n" + ($lines -join "`n") + "`n  $fix")
}

# Makes sure $Dir is a working virtual environment with pip.  Returns the path of its python.exe.
function Initialize-Venv {
    param([string]$Dir, [int[]]$Preferred, [string]$Explicit = "", [switch]$Recreate, [switch]$InstallPython, [string]$For = "the studio")
    $min = ($Preferred | Measure-Object -Minimum).Minimum
    $max = ($Preferred | Measure-Object -Maximum).Maximum
    $exe = Join-Path $Dir "Scripts\python.exe"
    $state = Test-Venv $Dir $min $max
    if ($state -eq "ok" -and $Recreate) { $state = "broken: -Recreate was given" }
    # look for a Python before anything is deleted, so that a failed search leaves the old environment in place
    $py = $null
    if ($state -ne "ok") { $py = Get-PythonOrStop -Preferred $Preferred -Explicit $Explicit -Exclude $Dir -InstallPython:$InstallPython -For $For }
    if ($state -like "broken*") {
        Write-Warn "The environment in $Dir cannot be used ($($state.Substring(8))). It will be rebuilt."
        Assert-NotRunning $Dir "The studio"
        $looksLikeVenv = (Test-Path -LiteralPath (Join-Path $Dir "pyvenv.cfg")) -or (Test-Path -LiteralPath (Join-Path $Dir "Lib\site-packages"))
        if (-not $looksLikeVenv) { Stop-Install "$Dir exists but is not a Python virtual environment, so it was left alone. Move or delete that folder and run the installer again." }
        try {
            Remove-Item -LiteralPath $Dir -Recurse -Force -ErrorAction Stop
        } catch {
            Stop-Install "Could not remove the old environment $Dir ($($_.Exception.Message)). Close any program using it, or delete the folder by hand, then run the installer again."
        }
        $state = "missing"
    }
    if ($state -eq "missing") {
        Write-Info "Creating the environment $Dir with Python $($py.Version) ($($py.Path))"
        $code = Invoke-Native $py.Path @("-m", "venv", $Dir)
        if ($code -ne 0 -or -not (Test-Path -LiteralPath $exe)) {
            Stop-Install "Could not create the environment in $Dir (exit code $code). Check that the disk is not full and that an antivirus is not blocking python.exe."
        }
    } else {
        Write-Info "Using the existing environment $Dir (missing and outdated packages will be updated)."
    }
    # pip can be missing or damaged in an old environment
    $pip = Get-NativeOutput $exe @("-m", "pip", "--version")
    if ($pip.Code -ne 0) {
        Write-Warn "pip does not work in this environment; repairing it."
        $code = Invoke-Native $exe @("-m", "ensurepip", "--upgrade")
        $pip = Get-NativeOutput $exe @("-m", "pip", "--version")
        if ($pip.Code -ne 0) { Stop-Install "pip could not be repaired in $Dir. Run the installer again with -Recreate to rebuild the environment." }
    }
    [void](Invoke-Pip $exe @("install", "--upgrade", "pip", "setuptools", "wheel", "--quiet") "Updating pip" -Optional)
    return $exe
}

# ---------------------------------------------------------------- GPU and PyTorch build

# @{ Vendor = "nvidia" | "none"; Name; Driver (major, 0 = unknown); CC (compute capability, 0 = unknown) }
function Get-GpuInfo {
    $info = @{ Vendor = "none"; Name = ""; Driver = 0; CC = 0.0 }
    $smi = $null
    $cmd = Get-Command nvidia-smi -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { $smi = $cmd.Source }
    if (-not $smi) {
        foreach ($c in @("$env:SystemRoot\System32\nvidia-smi.exe", "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe")) {
            if (Test-Path -LiteralPath $c) { $smi = $c; break }
        }
    }
    if ($smi) {
        # compute_cap is unknown to old drivers, so ask twice
        foreach ($query in @("name,driver_version,compute_cap", "name,driver_version")) {
            $r = Get-NativeOutput $smi @("--query-gpu=$query", "--format=csv,noheader")
            if ($r.Code -ne 0) { continue }
            foreach ($line in ($r.Text -split "`n")) {
                $m = [regex]::Match($line.Trim(), "^(.+?),\s*(\d+)\.[\d.]+(?:,\s*(\d+(?:\.\d+)?))?\s*$")
                if (-not $m.Success) { continue }
                $cc = 0.0
                if ($m.Groups[3].Success) { $cc = [double]::Parse($m.Groups[3].Value, [System.Globalization.CultureInfo]::InvariantCulture) }
                if ($info.Vendor -eq "none" -or $cc -gt $info.CC) {
                    $info = @{ Vendor = "nvidia"; Name = $m.Groups[1].Value.Trim(); Driver = [int]$m.Groups[2].Value; CC = $cc }
                }
            }
            if ($info.Vendor -eq "nvidia") { return $info }
        }
        Write-Warn "nvidia-smi is installed but did not answer. The NVIDIA driver may be broken; reinstalling it usually fixes this."
    }
    try {
        $names = @(Get-CimInstance Win32_VideoController -ErrorAction Stop | ForEach-Object { $_.Name })
        $nv = $names | Where-Object { $_ -match "NVIDIA" } | Select-Object -First 1
        if ($nv) { return @{ Vendor = "nvidia"; Name = $nv; Driver = 0; CC = 0.0 } }
        if ($names.Count -gt 0) { $info.Name = ($names -join ", ") }
    } catch { }
    return $info
}

# cu130 : RTX 50-series always; RTX 20-series and newer when the driver is 580+
# cu126 : every other NVIDIA card (driver 528+)
# cpu   : no NVIDIA card
function Select-TorchBuild($Gpu) {
    if ($Gpu.Vendor -ne "nvidia") { return "cpu" }
    if ($Gpu.CC -ge 12.0) { return "cu130" }
    if ($Gpu.Driver -ge 580 -and $Gpu.CC -ge 7.5) { return "cu130" }
    return "cu126"
}

function Get-TorchIndex([string]$Build) { return "https://download.pytorch.org/whl/$Build" }

# Build tag of the PyTorch in an environment: "cu130", "cpu", "" when PyTorch is absent, "broken" when it cannot be imported.
function Get-InstalledTorchBuild([string]$Python) {
    $r = Get-NativeOutput $Python @("-c", "import importlib.metadata as m; print('TV|' + m.version('torch'))")
    $line = ($r.Text -split "`n" | Where-Object { $_ -like "TV|*" } | Select-Object -Last 1)
    if ($r.Code -ne 0 -or -not $line) { return "" }
    $r2 = Get-NativeOutput $Python @("-c", "import torch, torchvision; print('TI|ok')")
    if ($r2.Code -ne 0 -or $r2.Text -notmatch "TI\|ok") { return "broken" }
    $ver = $line.Trim().Substring(3)
    if ($ver -match "\+(.+)$") { return $Matches[1] }
    return "cpu"
}

function Test-TorchCuda([string]$Python) {
    $r = Get-NativeOutput $Python @("-c", "import torch; x = torch.ones(4, device='cuda'); print('CUDAOK|' + str(float((x * 2).sum())))")
    return ($r.Code -eq 0 -and $r.Text -match "CUDAOK\|8")
}

# Installs PyTorch of the wanted build, replacing a different build or a damaged copy.
function Install-Torch {
    param([string]$Python, [string]$Build)
    $have = Get-InstalledTorchBuild $Python
    if ($have -and $have -ne $Build) {
        if ($have -eq "broken") { Write-Warn "The installed PyTorch cannot be imported; reinstalling it." }
        else { Write-Info "Replacing PyTorch build '$have' with '$Build'." }
        [void](Invoke-Pip $Python @("uninstall", "-y", "torch", "torchvision", "torchaudio") "Removing the old PyTorch" -Optional)
    }
    # torchaudio is not used, and a copy left from an older PyTorch stops everything from importing
    $ta = Get-NativeOutput $Python @("-c", "import importlib.metadata as m; print('TA|' + m.version('torchaudio'))")
    if ($ta.Code -eq 0 -and $ta.Text -match "TA\|") {
        Write-Info "Removing torchaudio (not used; a stale copy breaks imports)."
        [void](Invoke-Pip $Python @("uninstall", "-y", "torchaudio") "Removing torchaudio" -Optional)
    }
    $size = "about 2.5 GB"
    if ($Build -eq "cpu") { $size = "about 250 MB" }
    Write-Info "Installing PyTorch ($Build, $size when it has to be downloaded) from $(Get-TorchIndex $Build)"
    [void](Invoke-Pip $Python @("install", "--upgrade", "torch", "torchvision", "--index-url", (Get-TorchIndex $Build)) "Installing PyTorch")
    $now = Get-InstalledTorchBuild $Python
    if ($now -ne $Build) {
        Write-Warn "PyTorch reports build '$now' instead of '$Build'; reinstalling it cleanly."
        [void](Invoke-Pip $Python @("install", "--force-reinstall", "--no-deps", "torch", "torchvision", "--index-url", (Get-TorchIndex $Build)) "Reinstalling PyTorch")
        $now = Get-InstalledTorchBuild $Python
        if ($now -ne $Build) { Stop-Install "PyTorch build '$Build' could not be installed (found '$now')." }
    }
}

# Installs PyTorch for the detected card and proves that the card really computes with it.
# $Requested is "auto", "cu126", "cu130" or "cpu".  Returns the build that was installed.
function Install-TorchForMachine {
    param([string]$Python, [string]$Requested = "auto")
    $build = $Requested
    $gpu = $null
    if ($Requested -eq "auto") {
        $gpu = Get-GpuInfo
        $build = Select-TorchBuild $gpu
        if ($gpu.Vendor -eq "nvidia") {
            $drv = "unknown"; if ($gpu.Driver -gt 0) { $drv = "$($gpu.Driver)" }
            $cc = "unknown"; if ($gpu.CC -gt 0) { $cc = "$($gpu.CC)" }
            Write-Info "NVIDIA card: $($gpu.Name) | driver $drv | compute capability $cc -> PyTorch build $build"
            if ($gpu.CC -ge 12.0 -and $gpu.Driver -gt 0 -and $gpu.Driver -lt 580) { Write-Warn "RTX 50-series cards need NVIDIA driver 580 or newer. Update the driver from nvidia.com." }
            if ($gpu.Driver -gt 0 -and $gpu.Driver -lt 528) { Write-Warn "NVIDIA driver $($gpu.Driver) is too old for current PyTorch (528 or newer is needed). Update the driver from nvidia.com." }
        } else {
            $what = "No NVIDIA graphics card was found"
            if ($gpu.Name) { $what += " (found: $($gpu.Name))" }
            Write-Warn "$what. Installing the CPU build of PyTorch: everything works, but training is very slow."
        }
    }
    Install-Torch $Python $build
    if ($build -ne "cpu") {
        if (Test-TorchCuda $Python) {
            Write-Ok "The graphics card computes with PyTorch $build."
        } elseif ($build -eq "cu130" -and $Requested -eq "auto") {
            Write-Warn "PyTorch cu130 cannot use this card. Trying the cu126 build instead."
            $build = "cu126"
            Install-Torch $Python $build
            if (Test-TorchCuda $Python) { Write-Ok "The graphics card computes with PyTorch cu126." }
            else { Write-Warn "PyTorch still cannot use the graphics card. Update the NVIDIA driver and run the installer again; until then training runs on the CPU." }
        } else {
            Write-Warn "PyTorch $build is installed but cannot use the graphics card. Update the NVIDIA driver and run the installer again; until then training runs on the CPU."
        }
    }
    return $build
}

# A pip constraints file that pins PyTorch to what is installed, so that no later
# "pip install" swaps the CUDA build for the CPU-only wheel on PyPI.
function New-TorchConstraints([string]$Python) {
    $r = Get-NativeOutput $Python @("-c", "import importlib.metadata as m; print('PIN|torch==' + m.version('torch')); print('PIN|torchvision==' + m.version('torchvision'))")
    $pins = @($r.Text -split "`n" | Where-Object { $_ -like "PIN|*" } | ForEach-Object { $_.Trim().Substring(4) })
    if ($r.Code -ne 0 -or $pins.Count -ne 2) { Stop-Install "PyTorch is not installed correctly in this environment." }
    $file = Join-Path ([System.IO.Path]::GetTempPath()) ("loramaker-constraints-" + [System.Guid]::NewGuid().ToString("N") + ".txt")
    [System.IO.File]::WriteAllLines($file, $pins, (New-Object System.Text.UTF8Encoding $false))
    Write-Log ("constraints: " + ($pins -join ", "))
    return $file
}

# ---------------------------------------------------------------- machine checks

function Test-Machine {
    param([string]$Dir, [double]$NeedGb)
    if (-not [Environment]::Is64BitOperatingSystem) { Stop-Install "A 64-bit Windows is required (PyTorch has no 32-bit build)." }
    try {
        $root = [System.IO.Path]::GetPathRoot($Dir)
        $free = [math]::Round((New-Object System.IO.DriveInfo $root).AvailableFreeSpace / 1GB, 1)
        if ($free -lt $NeedGb) { Write-Warn "Only $free GB are free on $root; about $NeedGb GB are needed. The installation may stop with a 'No space left' error." }
        else { Write-Log "free space on ${root}: $free GB" }
    } catch { }
    if ($Dir.Length -gt 90) {
        $long = 0
        try { $long = (Get-ItemProperty "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -ErrorAction Stop).LongPathsEnabled } catch { }
        if ($long -ne 1) { Write-Warn "The folder path is long ($($Dir.Length) characters) and Windows long paths are off. If the installation fails with 'file name too long', move the folder closer to the drive root (for example C:\LoraMaker)." }
    }
    if ($Dir -match "\\OneDrive\\|\\Dropbox\\|\\Google Drive\\") { Write-Warn "The folder is inside a cloud-synced directory. Syncing tens of thousands of small files slows the installation and can lock files; a normal folder is safer." }
}

# ---------------------------------------------------------------- git checkouts and settings

# Clones $Url into $Dir, or reuses a complete checkout.  $Marker is a relative path that must exist in a good checkout.
function Initialize-Checkout {
    param([string]$Url, [string]$Dir, [string]$Marker, [string]$Branch = "", [string]$Ref = "", [switch]$Update)
    $git = Get-Command git -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $git) { Stop-Install "git is required. Install it from https://git-scm.com/download/win (or: winget install Git.Git), open a new window and run this installer again." }
    $git = $git.Source
    $good = Test-Path -LiteralPath (Join-Path $Dir $Marker)
    if ((Test-Path -LiteralPath $Dir) -and -not $good) {
        $entries = @(Get-ChildItem -LiteralPath $Dir -Force -ErrorAction SilentlyContinue | Where-Object { $_.Name -ne ".git" })
        if ($entries.Count -gt 0 -and -not (Test-Path -LiteralPath (Join-Path $Dir ".git"))) {
            Stop-Install "$Dir exists but is not a checkout of $Url, so it was left alone. Move or delete that folder and run the installer again."
        }
        Write-Warn "$Dir is an unfinished download; fetching it again."
        try { Remove-Item -LiteralPath $Dir -Recurse -Force -ErrorAction Stop } catch { Stop-Install "Could not remove $Dir ($($_.Exception.Message)). Delete the folder by hand and run the installer again." }
    }
    if (-not (Test-Path -LiteralPath $Dir)) {
        Write-Info "Downloading $Url"
        $a = @("clone", "--depth", "1")
        if ($Ref) { $a += @("--branch", $Ref) } elseif ($Branch) { $a += @("--branch", $Branch) }
        $a += @($Url, $Dir)
        $code = Invoke-Native $git $a
        if ($code -ne 0) {
            Start-Sleep -Seconds 5
            if (Test-Path -LiteralPath $Dir) { Remove-Item -LiteralPath $Dir -Recurse -Force -ErrorAction SilentlyContinue }
            $code = Invoke-Native $git $a
        }
        if ($code -ne 0 -or -not (Test-Path -LiteralPath (Join-Path $Dir $Marker))) { Stop-Install "Could not download $Url (git exit code $code). Check the internet connection and run the installer again." }
    } elseif ($Update) {
        Write-Info "Updating $Dir"
        $target = $Ref; if (-not $target) { $target = $Branch }
        $dirty = Get-NativeOutput $git @("-C", $Dir, "status", "--porcelain", "--untracked-files=no")
        if ($dirty.Code -ne 0 -or $dirty.Text) {
            Write-Warn "The checkout $Dir has local changes, so it was not updated."
        } else {
            $fa = @("-C", $Dir, "fetch", "--depth", "1", "origin"); if ($target) { $fa += $target }
            $code = Invoke-Native $git $fa
            # the checkout is shallow, so the new version replaces the old one instead of being merged
            if ($code -eq 0) { $code = Invoke-Native $git @("-C", $Dir, "reset", "--hard", "FETCH_HEAD") }
            if ($code -ne 0) { Write-Warn "The checkout could not be updated (no connection?). Keeping the version that is there." }
        }
    } else {
        Write-Info "Using the existing checkout $Dir (run with -Update to fetch the newest version)."
    }
}

# Adds or replaces keys in user_settings.json without losing the others.  A damaged file is kept as a backup.
function Set-StudioSettings {
    param([string]$File, [hashtable]$Values)
    $obj = [ordered]@{}
    if (Test-Path -LiteralPath $File) {
        try {
            $raw = [System.IO.File]::ReadAllText($File)
            if ($raw.Trim()) {
                $data = $raw | ConvertFrom-Json
                if ($data -isnot [System.Management.Automation.PSCustomObject]) { throw "not a JSON object" }
                $data.PSObject.Properties | ForEach-Object { $obj[$_.Name] = $_.Value }
            }
        } catch {
            $backup = "$File.damaged-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
            Copy-Item -LiteralPath $File -Destination $backup -Force
            Write-Warn "user_settings.json could not be read ($($_.Exception.Message)). A copy was saved as $backup and a new file was started."
            $obj = [ordered]@{}
        }
    }
    foreach ($k in $Values.Keys) { $obj[$k] = $Values[$k] }
    $json = (New-Object PSObject -Property $obj) | ConvertTo-Json -Depth 8
    $tmp = "$File.tmp"
    [System.IO.File]::WriteAllText($tmp, $json, (New-Object System.Text.UTF8Encoding $false))
    Move-Item -LiteralPath $tmp -Destination $File -Force
}

function Write-Summary([string]$Title) {
    Write-Host ""
    Write-Host "==============================================================" -ForegroundColor Green
    Write-Host "  $Title" -ForegroundColor Green
    if ($script:Warnings.Count -gt 0) {
        Write-Host "  Finished with $($script:Warnings.Count) warning(s):" -ForegroundColor Yellow
        foreach ($w in $script:Warnings) { Write-Host "   - $w" -ForegroundColor Yellow }
    }
    if ($script:InstallLog) { Write-Host "  Log: $script:InstallLog" -ForegroundColor Gray }
    Write-Host "==============================================================" -ForegroundColor Green
}
