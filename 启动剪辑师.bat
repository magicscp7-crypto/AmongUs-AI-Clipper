@echo off
chcp 65001 >nul
title AU Studio - Among Us AI Clipper
cd /d "%~dp0"

echo ==================================================
echo   AU Studio - Among Us AI Clipper
echo ==================================================
echo.

if exist ".venv\Scripts\python.exe" goto :RUN_APP

echo [First Run] Initializing Python environment...
if exist "%~dp0tools\uv.exe" goto :INIT_LOCAL_UV
where uv >nul 2>nul
if %errorlevel%==0 goto :INIT_UV
goto :INIT_PYTHON

:INIT_LOCAL_UV
echo [Env] Using bundled uv to prepare Python 3.12...
"%~dp0tools\uv.exe" venv --python 3.12 .venv
if errorlevel 1 goto :ERR_ENV
goto :RUN_WIZARD

:INIT_UV
echo [Env] Using uv to create Python 3.12 venv...
uv venv --python 3.12 .venv
if errorlevel 1 goto :ERR_ENV
goto :RUN_WIZARD

:INIT_PYTHON
echo [Env] Using system Python to create venv...
where python >nul 2>nul
if %errorlevel%==0 goto :VENV_PY
where py >nul 2>nul
if %errorlevel%==0 goto :VENV_PY3
echo [Error] Python 3.10~3.12 not found! Please install Python and check Add to PATH.
echo Download: https://www.python.org/downloads/
pause
exit /b 1

:VENV_PY
python -m venv .venv
goto :RUN_WIZARD

:VENV_PY3
py -3 -m venv .venv
goto :RUN_WIZARD

:RUN_WIZARD
if not exist ".venv\Scripts\python.exe" goto :ERR_ENV
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\setup_wizard.py"
if errorlevel 1 goto :ERR_DEPS
goto :RUN_APP

:ERR_ENV
echo [Error] Failed to create virtual environment.
pause
exit /b 1

:ERR_DEPS
echo [Error] Failed to install dependencies. Please re-run setup wizard.
pause
exit /b 1

:RUN_APP
echo Starting AU Studio Web UI at http://127.0.0.1:8765 ...
echo Close this window or press Ctrl+C to stop.
echo.

"%~dp0.venv\Scripts\python.exe" "%~dp0run_web.py"
if errorlevel 1 goto :ERR_APP
goto :EOF

:ERR_APP
echo.
echo [Error] Application exited unexpectedly. See message above.
pause
