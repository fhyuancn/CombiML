
@echo off
setlocal
cd /d "%~dp0"

echo ==========================================
echo       CombiML Windows Builder
echo ==========================================

set "PYTHON=.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo ERROR: Python environment not found.
    pause
    exit /b 1
)

echo.
echo Installing project requirements...
"%PYTHON%" -m pip install -r requirements.txt

if errorlevel 1 goto FAILED

echo.
echo Installing PyInstaller...
"%PYTHON%" -m pip install pyinstaller

if errorlevel 1 goto FAILED

echo.
echo Building CombiML...

"%PYTHON%" -m PyInstaller --noconfirm --clean --onedir --name CombiML --collect-all combiml --collect-all model launcher.py

if errorlevel 1 goto FAILED

echo.
echo ==========================================
echo BUILD SUCCESSFUL!
echo ==========================================

explorer "%~dp0dist\CombiML"

pause
exit /b 0

:FAILED
echo.
echo BUILD FAILED!
pause
exit /b 1