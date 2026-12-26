@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion

cd /d "%~dp0"

echo ==================================================
echo   Windows 实时视频翻译软件 + Antigravity MCP
echo ==================================================

where python >nul 2>nul
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10+ 并勾选 Add Python to PATH。
    echo 下载地址: https://www.python.org/downloads/windows/
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] 正在创建独立虚拟环境 .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败。
        pause
        exit /b 1
    )
)

call ".venv\Scripts\activate.bat"

if not exist ".venv\.deps_installed" (
    echo [2/3] 首次运行，正在安装依赖（PySide6 / faster-whisper / rapidocr / mcp / pyaudiowpatch）...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请检查网络或配置国内镜像后重试。
        pause
        exit /b 1
    )
    pip install --no-deps -e .
    type nul > ".venv\.deps_installed"
)

echo [3/3] 正在无黑框启动桌面主控台、悬浮字幕窗与 Antigravity MCP (http://127.0.0.1:8765/mcp) ...
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m video_translator %*
    exit /b 0
)

python -m video_translator %*
if errorlevel 1 (
    echo.
    echo [提示] 程序异常退出，请查看上方日志信息。
    pause
)
