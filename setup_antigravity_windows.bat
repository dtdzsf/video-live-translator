@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0"

echo ==============================================================
echo   一键配置 Antigravity MCP + 安装伴看 Skill + 环境体检
echo ==============================================================

if exist ".venv\Scripts\python.exe" (
    call ".venv\Scripts\activate.bat"
) else (
    where python >nul 2>nul
    if errorlevel 1 (
        echo [错误] 未检测到 Python 3.10+，请先运行一次 start_windows.bat 或安装 Python。
        pause
        exit /b 1
    )
)

set PYTHONPATH=%~dp0src;%PYTHONPATH%

echo.
echo [1/3] 正在合并写入 Antigravity mcp_config.json 并安装 video-companion Skill ...
python -m video_translator --install-mcp

echo.
echo [2/3] 正在 Windows 桌面创建一键启动快捷方式 ...
python -m video_translator --create-shortcut

echo.
echo [3/3] 正在运行 Windows 环境与设备体检 ...
python -m video_translator --doctor

echo.
echo 配置完成！接下来双击 start_windows.bat 或桌面快捷方式即可使用。
pause
