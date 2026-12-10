@echo off
chcp 65001 >nul
title AU Studio — 环境体检与可选依赖安装向导
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :LAUNCH_WIZARD

if exist "%~dp0tools\uv.exe" (
  echo [环境] 使用内置 uv 自动准备 Python 3.12 环境（无需手动安装 Python）...
  "%~dp0tools\uv.exe" venv --python 3.12 .venv
  if errorlevel 1 goto :ERR
  goto :LAUNCH_WIZARD
)

where uv >nul 2>nul
if %errorlevel%==0 (
  uv venv --python 3.12 .venv
  if errorlevel 1 goto :ERR
  goto :LAUNCH_WIZARD
)

where python >nul 2>nul
if %errorlevel%==0 (
  python -m venv .venv
  if errorlevel 1 goto :ERR
  goto :LAUNCH_WIZARD
)

echo [错误] 未检测到 Python，请先安装 Python 3.10 ~ 3.12 并勾选 "Add python.exe to PATH"！
goto :END

:LAUNCH_WIZARD
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\setup_wizard.py"
goto :END

:ERR
echo [错误] 创建虚拟环境失败，请检查网络连接或磁盘空间。

:END
echo.
pause
