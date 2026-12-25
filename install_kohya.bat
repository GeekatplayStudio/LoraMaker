@echo off
setlocal
title Geekatplay LoRA Maker - kohya trainer installation
cd /d "%~dp0"

rem All the work is done by install_kohya.ps1; this file only starts it so that a double-click works.
set "PS=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if not exist "%PS%" set "PS=powershell.exe"

"%PS%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0install_kohya.ps1" %*
set "RC=%errorlevel%"
echo.
if not "%RC%"=="0" echo Installation did not finish. Read the [ERROR] line above, fix it, and run install_kohya.bat again.
pause
exit /b %RC%
