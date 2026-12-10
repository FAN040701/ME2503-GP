@echo off
setlocal
cd /d "%~dp0"
if exist "..\.venv\Scripts\python.exe" (
  "..\.venv\Scripts\python.exe" app.py
) else if exist "..\..\.demo-venv\Scripts\python.exe" (
  "..\..\.demo-venv\Scripts\python.exe" app.py
) else (
  python app.py
)
if errorlevel 1 (
  echo Run SETUP_WINDOWS.cmd once, then start this file again.
  pause
)
