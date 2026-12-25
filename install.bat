@echo off
setlocal
title Geekatplay LoRA Maker - Installation
cd /d "%~dp0"

rem All the work is done by install.ps1; this file only starts it in a way that works on every
rem Windows 10 / 11, including machines where running PowerShell scripts is switched off.
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%PS%" set "PS=powershell.exe"

"%PS%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo Installation did not finish. Read the [ERROR] line above, fix it, and run install.bat again.
    echo.
    pause
    exit /b %RC%
)

echo %* | findstr /i /c:"-NoLaunch" >nul && exit /b 0
set "LAUNCH=Y"
set /p LAUNCH="Start the studio now? (Y/N) [Y]: "
if /i "%LAUNCH:~0,1%"=="Y" call "%~dp0start.bat"
exit /b 0
