@echo off
chcp 65001 >nul
setlocal
title "Geekatplay LoRA Maker - Setup and Installation"
cd /d "%~dp0"

echo ==============================================================
echo   Geekatplay LoRA Maker - Automated Installation
echo   Geekatplay Studio - Vladimir Chopine
echo   https://github.com/GeekatplayStudio/LoraMaker.git
echo ==============================================================
echo.

:: 1. Python
where python >nul 2>&1
if %errorlevel% equ 0 goto :check_py_version
echo [ERROR] Python was not found in your system PATH.
echo Install Python 3.10 - 3.13 from https://www.python.org/downloads/ and tick "Add Python to PATH".
echo.
pause
exit /b 1

:check_py_version
python -c "import sys; exit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)" >nul 2>&1
if %errorlevel% equ 0 goto :py_ok
echo [ERROR] Python 3.10 - 3.13 is required. Found:
python --version
echo.
pause
exit /b 1

:py_ok
for /f "tokens=*" %%i in ('python --version') do set PY_VER=%%i
echo [INFO] Detected %PY_VER%

:: 2. Virtual environment
if exist "venv\Scripts\python.exe" goto :venv_exists
echo [INFO] Creating Python virtual environment in .\venv ...
python -m venv venv
if %errorlevel% neq 0 (
    echo [ERROR] Failed to create virtual environment 'venv'.
    pause
    exit /b 1
)
echo [INFO] Virtual environment created.
goto :after_venv

:venv_exists
echo [INFO] Existing virtual environment found in .\venv (packages will be upgraded in place).

:after_venv
set "PY=venv\Scripts\python.exe"

:: 3. pip
echo [INFO] Upgrading pip, setuptools and wheel...
"%PY%" -m pip install --upgrade pip setuptools wheel --quiet

:: 4. PyTorch build: cu126 for driver 528+ (up to RTX 40xx), cu130 for RTX 50xx / driver 580+, cpu otherwise
set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
set "TORCH_CHOICE=cpu"
where nvidia-smi >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARN] nvidia-smi not found: installing CPU-only PyTorch. Training will be very slow.
    goto :install_torch
)
for /f "tokens=1,2,3 delims=," %%a in ('nvidia-smi --query-gpu=name^,driver_version^,compute_cap --format^=csv^,noheader 2^>nul') do (
    set "GPU_NAME=%%a"
    set "GPU_DRIVER=%%b"
    set "GPU_CC=%%c"
)
set "GPU_DRIVER=%GPU_DRIVER: =%"
set "GPU_CC=%GPU_CC: =%"
echo [INFO] NVIDIA GPU:%GPU_NAME% ^| driver %GPU_DRIVER% ^| compute capability %GPU_CC%
set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
set "TORCH_CHOICE=cu126"
for /f "tokens=1 delims=." %%v in ("%GPU_DRIVER%") do set /a DRV_MAJOR=%%v
for /f "tokens=1 delims=." %%v in ("%GPU_CC%") do set /a CC_MAJOR=%%v
if %DRV_MAJOR% geq 580 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
    set "TORCH_CHOICE=cu130"
)
if %CC_MAJOR% geq 12 (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cu130"
    set "TORCH_CHOICE=cu130"
    if %DRV_MAJOR% lss 580 echo [WARN] RTX 50-series needs NVIDIA driver 580+ for CUDA 13. Please update the driver.
)

:install_torch
echo [INFO] Installing PyTorch (%TORCH_CHOICE%) from %TORCH_INDEX% ...
"%PY%" -m pip install --upgrade torch torchvision --index-url %TORCH_INDEX%
if %errorlevel% neq 0 (
    echo [ERROR] PyTorch installation failed.
    pause
    exit /b 1
)
:: torchaudio is not used and a stale copy breaks imports after a torch upgrade
"%PY%" -m pip uninstall -y torchaudio >nul 2>&1

:: 5. Requirements
echo.
echo [INFO] Installing studio packages from requirements.txt...
"%PY%" -m pip install --upgrade -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Encountered an error installing packages from requirements.txt.
    pause
    exit /b 1
)

:: 6. Verification
echo.
echo [INFO] Verifying installation and environment health...
"%PY%" -c "import torch; print('  [OK] torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
if %errorlevel% neq 0 goto :verify_failed
"%PY%" -c "import diffusers, transformers, peft, accelerate, cv2, fastapi, uvicorn, safetensors, ollama; print('  [OK] diffusers', diffusers.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| accelerate', accelerate.__version__)"
if %errorlevel% neq 0 goto :verify_failed
"%PY%" -c "import bitsandbytes" >nul 2>&1 || echo   [WARN] bitsandbytes unavailable: the trainer will use plain AdamW.
"%PY%" -c "import prodigyopt" >nul 2>&1 || echo   [WARN] prodigyopt unavailable: the Prodigy option falls back to AdamW.

echo.
echo ==============================================================
echo   Geekatplay LoRA Maker installation completed successfully.
echo   Launch anytime by running: start.bat
echo   Optional (FLUX / SD3 training): install_kohya.ps1
echo ==============================================================
echo.
set /p LAUNCH="Launch the studio now? (Y/N) [default: Y]: "
if /i "%LAUNCH%"=="" set LAUNCH=Y
if /i "%LAUNCH%"=="Y" call start.bat
exit /b 0

:verify_failed
echo [ERROR] Verification failed; see the messages above.
pause
exit /b 1
