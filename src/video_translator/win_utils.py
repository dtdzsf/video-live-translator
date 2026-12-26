"""Windows utilities: environment doctor, one-click Antigravity MCP + Skill installer, and desktop shortcut."""

from __future__ import annotations

import importlib.util
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from .audio_asr import list_windows_loopback_devices
from .config import AppConfig


def _default_skill_source() -> Optional[Path]:
    # Locate bundled antigravity-skill/video-companion/SKILL.md relative to repo root.
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir.parent.parent / "antigravity-skill" / "video-companion" / "SKILL.md",
        Path.cwd() / "antigravity-skill" / "video-companion" / "SKILL.md",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def install_antigravity_mcp_and_skill(
    config: AppConfig,
    home_dir: Optional[Path] = None,
    skill_source: Optional[Path] = None,
) -> dict[str, Any]:
    """Safely merge video-translator into ~/.gemini/config/mcp_config.json and install Companion Skill."""
    home = home_dir if home_dir is not None else Path.home()
    gemini_cfg_dir = home / ".gemini" / "config"
    gemini_cfg_dir.mkdir(parents=True, exist_ok=True)
    mcp_cfg_path = gemini_cfg_dir / "mcp_config.json"

    backup_path: Optional[Path] = None
    existing: dict[str, Any] = {}
    if mcp_cfg_path.exists():
        backup_path = gemini_cfg_dir / "mcp_config.json.bak"
        shutil.copy2(mcp_cfg_path, backup_path)
        try:
            parsed = json.loads(mcp_cfg_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing = parsed
        except (OSError, json.JSONDecodeError):
            existing = {}

    servers = existing.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
        existing["mcpServers"] = servers

    servers["video-translator"] = {
        "serverUrl": config.mcp_endpoint_url(),
        "tools": {
            "get_recent_transcript": {"eager": True},
            "search_transcript": {"eager": True},
            "capture_video_frame": {"eager": True},
            "push_overlay_subtitle": {"eager": True},
            "update_glossary": {"eager": True},
            "add_vocab_word": {"eager": True},
        },
    }

    mcp_cfg_path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Install bundled video-companion Antigravity Skill if available.
    src_skill = skill_source if skill_source is not None else _default_skill_source()
    skill_dest: Optional[Path] = None
    if src_skill is not None and src_skill.exists():
        skill_dir = gemini_cfg_dir / "skills" / "video-companion"
        skill_dir.mkdir(parents=True, exist_ok=True)
        skill_dest = skill_dir / "SKILL.md"
        shutil.copy2(src_skill, skill_dest)

    return {
        "ok": True,
        "mcp_config_path": str(mcp_cfg_path),
        "backup_path": str(backup_path) if backup_path else None,
        "mcp_url": config.mcp_endpoint_url(),
        "skill_installed_path": str(skill_dest) if skill_dest else None,
        "recommended_permission_rule": "mcp(video-translator/*)",
    }


def _check_port_available(host: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def run_environment_doctor(
    config: AppConfig,
    home_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Inspect local Python, dependencies, CUDA, audio devices, port, and Antigravity MCP config."""
    home = home_dir if home_dir is not None else Path.home()
    packages = [
        "mcp",
        "uvicorn",
        "starlette",
        "httpx",
        "numpy",
        "PIL",
        "mss",
        "PySide6",
        "faster_whisper",
        "rapidocr_onnxruntime",
        "pynput",
    ]
    if sys.platform == "win32":
        packages.append("pyaudiowpatch")

    dep_status = {pkg: bool(importlib.util.find_spec(pkg)) for pkg in packages}

    cuda_devices = 0
    if dep_status.get("faster_whisper"):
        try:
            import ctranslate2  # type: ignore[import-not-found]

            cuda_devices = int(ctranslate2.get_cuda_device_count())
        except Exception:
            cuda_devices = 0

    mcp_cfg_path = home / ".gemini" / "config" / "mcp_config.json"
    mcp_registered = False
    if mcp_cfg_path.exists():
        try:
            data = json.loads(mcp_cfg_path.read_text(encoding="utf-8"))
            mcp_registered = "video-translator" in (data.get("mcpServers") or {})
        except Exception:
            mcp_registered = False

    skill_path = home / ".gemini" / "config" / "skills" / "video-companion" / "SKILL.md"
    loopback_devices = list_windows_loopback_devices()

    return {
        "platform": sys.platform,
        "python_version": sys.version.split()[0],
        "dependencies": dep_status,
        "missing_dependencies": [k for k, ok in dep_status.items() if not ok],
        "cuda_gpu_count": cuda_devices,
        "windows_loopback_device_count": len(loopback_devices),
        "mcp_port": config.mcp_port,
        "mcp_port_available": _check_port_available("127.0.0.1", int(config.mcp_port)),
        "antigravity_mcp_registered": mcp_registered,
        "antigravity_mcp_config_path": str(mcp_cfg_path),
        "antigravity_skill_installed": skill_path.exists(),
    }


def format_doctor_report(report: dict[str, Any]) -> str:
    """Render a readable Chinese diagnostic checklist from run_environment_doctor()."""
    lines = [
        "=== Video Live Translator 环境体检报告 ===",
        f"系统平台: {report['platform']} | Python: {report['python_version']}",
        f"NVIDIA CUDA GPU: {report['cuda_gpu_count']} 块（>0 自动启用 GPU 加速）",
        f"Windows WASAPI 回环音频设备: {report['windows_loopback_device_count']} 个",
        f"MCP / Web 端口 {report['mcp_port']}: {'空闲可用' if report['mcp_port_available'] else '已被占用（可能程序已在运行）'}",
        f"Antigravity MCP 已注册: {'是' if report['antigravity_mcp_registered'] else '否（可运行 --install-mcp 一键写入）'}",
        f"Antigravity 伴看 Skill 已安装: {'是' if report['antigravity_skill_installed'] else '否（可运行 --install-mcp 一键安装）'}",
    ]
    missing = report.get("missing_dependencies") or []
    if missing:
        lines.append("缺少依赖: " + ", ".join(missing))
    else:
        lines.append("核心 Python 依赖: 全部齐全")
    return "\n".join(lines)


def create_windows_desktop_shortcut(project_root: Optional[Path] = None) -> dict[str, Any]:
    """Create a native Windows Desktop .lnk shortcut pointing to start_windows.bat."""
    if sys.platform != "win32":
        return {"ok": False, "error": "仅支持在 Windows 上创建桌面快捷方式"}

    root = (project_root or Path.cwd()).resolve()
    vbs_path = root / "launch_windows.vbs"
    bat_path = root / "start_windows.bat"
    target_path = vbs_path if vbs_path.exists() else bat_path
    if not target_path.exists():
        return {"ok": False, "error": f"未找到启动脚本: {bat_path}"}

    ps_script = (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "$WshShell = New-Object -ComObject WScript.Shell; "
        "$Desktop = [Environment]::GetFolderPath('Desktop'); "
        "$Shortcut = $WshShell.CreateShortcut((Join-Path $Desktop '实时视频翻译 (Antigravity).lnk')); "
        f"$Shortcut.TargetPath = '{str(target_path)}'; "
        f"$Shortcut.WorkingDirectory = '{str(root)}'; "
        "$Shortcut.Description = 'Windows 实时视频翻译 + Antigravity MCP'; "
        "$Shortcut.Save(); "
        "Write-Output $Shortcut.FullName"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        return {"ok": True, "shortcut_path": (res.stdout or "").strip()}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
