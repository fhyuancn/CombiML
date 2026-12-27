@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m combiml --selftest
) else (
    python -m combiml --selftest
)
pause
