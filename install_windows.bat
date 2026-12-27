@echo off
REM ==================================================================
REM  CombiML - one-time installer for Windows
REM  Creates a private Python environment (.venv) in this folder and
REM  installs everything. Re-running it is safe (it updates packages).
REM ==================================================================
setlocal
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo Python was not found. Install Python 3.10, 3.11 or 3.12 from https://www.python.org
    echo and tick "Add python.exe to PATH" during installation, then run this file again.
    pause
    exit /b 1
)
%PY% --version

if not exist ".venv\Scripts\python.exe" (
    echo Creating private environment .venv ...
    %PY% -m venv .venv || (echo Could not create the environment. & pause & exit /b 1)
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r requirements.txt || (echo Package installation failed - check your internet connection. & pause & exit /b 1)

echo.
echo Deep-learning models (FCN, CNN, TCN, GRU, LSTM, Transformer) need PyTorch.
echo   G = PyTorch with NVIDIA GPU support (needs an NVIDIA graphics card, ~2.5 GB download)
echo   C = PyTorch for CPU only (works on any PC, ~200 MB)
echo   S = skip (deep-learning models will be disabled)
choice /C GCS /M "Your choice"
if errorlevel 3 goto skiptorch
if errorlevel 2 goto cputorch
"%VPY%" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 (
    echo GPU build failed. See https://pytorch.org/get-started/locally/ for the right command.
    echo Installing the CPU build instead...
    goto cputorch
)
goto torchdone
:cputorch
"%VPY%" -m pip install torch
:torchdone
:skiptorch

echo.
echo Running the self-test (about 1 minute)...
"%VPY%" -m combiml --selftest
echo.
echo Installation finished. Start the program with launch_gui.bat
pause
