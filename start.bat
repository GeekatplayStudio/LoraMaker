@echo off
setlocal
title Geekatplay LoRA Maker
cd /d "%~dp0"
chcp 65001 >nul

echo ==============================================================
echo   Geekatplay LoRA Maker
echo   Video - dataset - captions - real LoRA training - A/B test
echo   Vladimir Chopine (Geekatplay Studio)
echo   https://github.com/GeekatplayStudio/LoraMaker.git
echo ==============================================================
echo.

set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" goto :need_install

rem The environment exists; make sure it still starts and has the web server packages.
"%PY%" -c "import uvicorn, fastapi, torch" >nul 2>&1
if %errorlevel% equ 0 goto :launch

echo [WARN] The Python environment is incomplete or damaged. Details:
"%PY%" "%~dp0scripts\check_install.py" --skip-app
goto :offer_install

:need_install
echo [WARN] The studio is not installed yet (no venv folder).

:offer_install
echo.
set "RUN_SETUP=Y"
set /p RUN_SETUP="Run the installer now? (Y/N) [Y]: "
if /i not "%RUN_SETUP:~0,1%"=="Y" exit /b 1
call "%~dp0install.bat" -NoLaunch
if errorlevel 1 exit /b 1
"%PY%" -c "import uvicorn, fastapi, torch" >nul 2>&1
if errorlevel 1 (
    echo [ERROR] The environment still does not work. See install.log and docs\INSTALL.md.
    pause
    exit /b 1
)

:launch
echo [INFO] Starting the studio. Press CTRL+C in this window to stop it.
echo.
"%PY%" "%~dp0run_app.py" %*
set "RC=%errorlevel%"
if not "%RC%"=="0" (
    echo.
    echo [ERROR] The studio stopped with error code %RC%. The lines above show why.
    echo         If it never started, run install.bat again; it repairs the environment.
    pause
)
exit /b %RC%
