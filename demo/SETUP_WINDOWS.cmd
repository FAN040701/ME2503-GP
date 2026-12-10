@echo off
setlocal
cd /d "%~dp0\.."
python -m venv .venv
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip install -r demo\requirements_demo.txt
if errorlevel 1 goto :failed
echo Setup complete. Open demo\START_DEMO.cmd to begin.
pause
exit /b 0
:failed
echo Setup did not complete. Install Python 3.10-3.13 and inspect the error above.
pause
exit /b 1
