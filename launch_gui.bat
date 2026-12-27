@echo off
REM Start the CombiML window. Keep this console open: it shows
REM messages that help if something goes wrong.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m combiml
) else (
    python -m combiml
)
if errorlevel 1 pause
