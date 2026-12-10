@echo off
chcp 65001 >nul
title AU Studio — Among Us AI 智能剪辑工作台
cd /d "%~dp0"

echo ==================================================
echo   AU Studio — Among Us AI 智能剪辑工作台
echo ==================================================
echo.

if exist ".venv\Scripts\python.exe" goto :RUN_APP

echo [首次运行] 未检测到本地虚拟环境，正在创建 Python 环境并进入智能安装向导...
if exist "%~dp0tools\uv.exe" goto :INIT_LOCAL_UV
where uv >nul 2>nul
if %errorlevel%==0 goto :INIT_UV
goto :INIT_PYTHON

:INIT_LOCAL_UV
echo [环境] 使用内置 uv，正在自动准备 Python 3.12 虚拟环境（无需手动装 Python）...
"%~dp0tools\uv.exe" venv --python 3.12 .venv
if errorlevel 1 goto :ERR_ENV
goto :RUN_WIZARD

:INIT_UV
echo [环境] 检测到 uv，正在创建 Python 3.12 虚拟环境...
uv venv --python 3.12 .venv
if errorlevel 1 goto :ERR_ENV
goto :RUN_WIZARD

:INIT_PYTHON
echo [环境] 未检测到 uv，尝试使用系统 Python 创建虚拟环境...
where python >nul 2>nul
if %errorlevel%==0 goto :VENV_PY
where py >nul 2>nul
if %errorlevel%==0 goto :VENV_PY3
echo [错误] 未检测到 Python，请先安装 Python 3.10 ~ 3.12 并勾选 "Add python.exe to PATH" 后重新双击！
echo 下载地址：https://www.python.org/downloads/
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
echo [错误] 虚拟环境创建失败，请检查 Python 或 uv 安装是否完整。
pause
exit /b 1

:ERR_DEPS
echo [错误] 依赖安装失败，请检查网络或重新运行「配置环境.bat」切换镜像源。
pause
exit /b 1

:RUN_APP
echo 正在启动本地 AU Studio 工作台，稍后会自动打开浏览器 http://127.0.0.1:8765 ...
echo 如需随时升级/切换语音依赖（轻量 / CPU / GPU），可双击「配置环境.bat」。
echo 如需停止服务，直接关闭此窗口或按 Ctrl+C。
echo.

"%~dp0.venv\Scripts\python.exe" "%~dp0run_web.py"

if errorlevel 1 goto :ERR_APP
goto :EOF

:ERR_APP
echo.
echo [提示] 程序异常退出，请查看上方报错信息。
pause
