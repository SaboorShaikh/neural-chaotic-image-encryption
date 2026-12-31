@echo off
setlocal
title Enable the GPU for NCI
cd /d "%~dp0"

set "PY="
where py >nul 2>nul
if %errorlevel%==0 (
    set "PY=py -3"
) else (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY goto nopython
%PY% -c "import sys" >nul 2>nul
if errorlevel 1 goto nopython

%PY% -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if not errorlevel 1 (
    echo GPU support is already installed.
    goto check
)

echo This installs PyTorch with NVIDIA CUDA support so the app can use your graphics card.
echo The download is about 2.5 GB. It needs an NVIDIA driver from 2023 or newer.
echo.
choice /M "Download and install it now"
if errorlevel 2 exit /b 0

rem A CPU-only PyTorch would block the GPU build, so remove it first.
%PY% -m pip uninstall -y torch >nul 2>nul
%PY% -m pip install --user --disable-pip-version-check torch --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto failed

:check
%PY% -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU found:', torch.cuda.get_device_name(0) if ok else 'none'); sys.exit(0 if ok else 1)"
if errorlevel 1 (
    echo PyTorch is installed but cannot see an NVIDIA GPU. Update the NVIDIA driver, restart, and run this again.
) else (
    echo Done. Start the app with "Start NCI.bat"; "Use the GPU" is ticked automatically.
)
pause
exit /b 0

:nopython
echo Python 3 was not found. Install it from https://www.python.org/downloads/ first.
pause
exit /b 1

:failed
echo The download failed. Check the internet connection and run this file again.
pause
exit /b 1
