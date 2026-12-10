@echo off
chcp 65001 >nul
title AU Studio - Hardware Check and Setup Wizard
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :LAUNCH_WIZARD
if exist "%~dp0tools\uv.exe" goto :USE_LOCAL_UV
where uv >nul 2>nul
if %errorlevel%==0 goto :USE_UV
where python >nul 2>nul
if %errorlevel%==0 goto :USE_PY
where py >nul 2>nul
if %errorlevel%==0 goto :USE_PY3

echo [Error] Python 3.10~3.12 not found! Please install Python and check Add to PATH.
pause
exit /b 1

:USE_LOCAL_UV
"%~dp0tools\uv.exe" venv --python 3.12 .venv
if errorlevel 1 goto :ERR
goto :LAUNCH_WIZARD

:USE_UV
uv venv --python 3.12 .venv
if errorlevel 1 goto :ERR
goto :LAUNCH_WIZARD

:USE_PY
python -m venv .venv
if errorlevel 1 goto :ERR
goto :LAUNCH_WIZARD

:USE_PY3
py -3 -m venv .venv
if errorlevel 1 goto :ERR
goto :LAUNCH_WIZARD

:LAUNCH_WIZARD
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\setup_wizard.py"
goto :END

:ERR
echo [Error] Failed to initialize .venv.

:END
echo.
pause
