@echo off
chcp 65001 >nul
rem AI 学术写作助手 · 一键启动
cd /d "%~dp0"

set "PY="
if exist "%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe" set "PY=%USERPROFILE%\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if defined PY goto :found_py

for /f "delims=" %%i in ('where python 2^>nul') do if not defined PY set "PY=%%i"

:found_py
if not defined PY goto :no_py

if exist "%~dp0.deps" set "PYTHONPATH=%~dp0.deps"
if not exist "%~dp0.deps" echo [提示] 未找到 .deps 目录，将使用当前 Python 环境中的依赖

echo 使用 Python: %PY%
echo 启动中... 浏览器访问 http://127.0.0.1:8000
"%PY%" -m uvicorn app:app --host 127.0.0.1 --port 8000
echo.
echo 服务已停止。
pause
exit /b 0

:no_py
echo [错误] 未找到可用的 python.exe，请安装 Python 3.10+ 并加入系统 PATH
pause
exit /b 1
