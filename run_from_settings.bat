@echo off
REM Run without the window using a settings file saved from the GUI.
REM Usage: drag a settings .json file onto this .bat, or
REM        run_from_settings.bat my_settings.json
cd /d "%~dp0"
if "%~1"=="" (
    echo Drag a settings .json file onto this file, or give its path as an argument.
    pause
    exit /b 1
)
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m combiml --cli "%~1"
) else (
    python -m combiml --cli "%~1"
)
pause
