"""Main CLI & GUI entrypoint for Windows Video Live Translator + Antigravity MCP."""

from __future__ import annotations

import argparse
import json
import logging
from logging.handlers import RotatingFileHandler
import signal
import sys
import time
from pathlib import Path
from typing import Optional

from .audio_asr import WindowsLoopbackAudioWorker, list_windows_loopback_devices
from .config import DEFAULT_CONFIG_FILENAME, load_config, save_config
from .mcp_server import BackgroundMCPServer, run_stdio_mcp_server
from .screen_ocr import ScreenOCRWorker
from .state import AppState
from .translator import TranslationEngine
from .tts_speaker import WindowsTTSSpeaker

logger = logging.getLogger(__name__)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="video-live-translator",
        description="Windows 实时视频翻译软件（系统声音听译 + 画面 OCR + 跨屏伴看台 + Antigravity MCP）",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path.cwd() / DEFAULT_CONFIG_FILENAME,
        help="配置文件路径（默认 ./config.json）",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="无界面后台模式（仅运行音视频采集 + Streamable HTTP MCP 与 Web 伴看台）",
    )
    parser.add_argument(
        "--stdio",
        action="store_true",
        help="以 Stdio MCP 模式启动（供 Antigravity stdio 配置直接拉起）",
    )
    parser.add_argument(
        "--list-audio-devices",
        action="store_true",
        help="列出当前 Windows 可用的 WASAPI 系统回环播放设备并退出",
    )
    parser.add_argument(
        "--mcp-port",
        type=int,
        default=None,
        help="覆盖配置中的 MCP / Web 伴看台端口（默认 8765）",
    )
    parser.add_argument(
        "--lan",
        action="store_true",
        help="允许局域网手机/平板访问 Web 伴看仪表盘（绑定 0.0.0.0）",
    )
    parser.add_argument(
        "--preset",
        choices=["general", "tech", "anime", "podcast"],
        default=None,
        help="启动时立即应用指定场景预设",
    )
    parser.add_argument(
        "--translate-subtitle",
        type=Path,
        default=None,
        help="离线批量把指定的 .srt/.vtt 字幕文件翻译为双语 .srt 并退出",
    )
    parser.add_argument(
        "--transcribe-video",
        type=Path,
        default=None,
        help="使用本地 faster-whisper 离线转写指定视频/音频文件并生成双语 .srt 后退出",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="执行 Windows 环境、GPU、音频回环设备与 Antigravity MCP 配置体检",
    )
    parser.add_argument(
        "--install-mcp",
        action="store_true",
        help="一键将 video-translator 合并写入 ~/.gemini/config/mcp_config.json 并安装伴看 Skill",
    )
    parser.add_argument(
        "--create-shortcut",
        action="store_true",
        help="在 Windows 桌面创建一键启动快捷方式 (.lnk)",
    )
    parser.add_argument(
        "--no-control-center",
        action="store_true",
        help="启动时不自动弹出桌面主控台，仅显示悬浮字幕窗（可随时从托盘打开）",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )
    return parser.parse_args(argv)


def _configure_logging(level_name: str, log_file: Optional[Path] = None) -> None:
    handlers: list[logging.Handler] = []
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(
                RotatingFileHandler(
                    log_file,
                    maxBytes=2 * 1024 * 1024,
                    backupCount=3,
                    encoding="utf-8",
                )
            )
        except OSError:
            pass
    if not handlers:
        handlers.append(logging.NullHandler())
    logging.basicConfig(
        level=getattr(logging, level_name),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    _configure_logging(args.log_level)

    if args.list_audio_devices:
        devices = list_windows_loopback_devices()
        print(json.dumps(devices, ensure_ascii=False, indent=2))
        return 0

    config_path: Path = args.config.resolve()
    config = load_config(config_path)
    if args.mcp_port is not None:
        config.mcp_port = int(args.mcp_port)
    if args.lan:
        config.allow_lan_dashboard = True
    if args.preset:
        config.apply_preset(args.preset)

    if args.doctor:
        from .win_utils import format_doctor_report, run_environment_doctor

        report = run_environment_doctor(config)
        print(format_doctor_report(report))
        return 0

    if args.install_mcp:
        from .win_utils import install_antigravity_mcp_and_skill

        res = install_antigravity_mcp_and_skill(config)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.create_shortcut:
        from .win_utils import create_windows_desktop_shortcut

        res = create_windows_desktop_shortcut(config_path.parent)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok") else 1

    if not config_path.exists():
        save_config(config, config_path)

    data_dir = config.resolved_data_dir(base_dir=config_path.parent)
    _configure_logging(args.log_level, log_file=data_dir / "app.log")
    state = AppState(config=config, data_dir=data_dir)
    translator = TranslationEngine(config=config, state=state)

    if args.translate_subtitle is not None:
        from .subtitle_file import translate_subtitle_file

        res = translate_subtitle_file(args.translate_subtitle, translator)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.transcribe_video is not None:
        from .subtitle_file import transcribe_media_file

        res = transcribe_media_file(args.transcribe_video, config, translator)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    audio_worker = WindowsLoopbackAudioWorker(config=config, state=state, translator=translator)
    ocr_worker = ScreenOCRWorker(config=config, state=state, translator=translator)
    tts_speaker = WindowsTTSSpeaker(config=config, state=state)

    if args.stdio:
        audio_worker.start()
        ocr_worker.start()
        tts_speaker.start()
        try:
            run_stdio_mcp_server(
                config=config,
                state=state,
                translator=translator,
                ocr_worker=ocr_worker,
            )
        finally:
            tts_speaker.stop()
            audio_worker.stop()
            ocr_worker.stop()
        return 0

    mcp_server: Optional[BackgroundMCPServer] = None
    if config.mcp_enabled or config.web_dashboard_enabled:
        mcp_server = BackgroundMCPServer(
            config=config,
            state=state,
            translator=translator,
            ocr_worker=ocr_worker,
        )
        mcp_server.start()
        logger.info("Antigravity MCP endpoint ready at %s", mcp_server.endpoint_url)
        if config.web_dashboard_enabled:
            logger.info("Live Web Companion Dashboard ready at %s", mcp_server.dashboard_url)
            if config.allow_lan_dashboard:
                logger.info("LAN Web Dashboard URL: %s", config.dashboard_url(prefer_lan=True))

    audio_worker.start()
    ocr_worker.start()
    tts_speaker.start()

    def _shutdown_workers() -> None:
        tts_speaker.stop()
        audio_worker.stop()
        ocr_worker.stop()
        if mcp_server is not None:
            mcp_server.stop()

    if args.headless:
        stop_requested = False

        def _handle_sig(_signum: int, _frame: object) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)
        logger.info("Running in headless mode. Press Ctrl+C to exit.")
        try:
            while not stop_requested:
                time.sleep(0.5)
        finally:
            _shutdown_workers()
        return 0

    from PySide6.QtWidgets import QApplication
    from .control_center import ControlCenterWindow
    from .overlay_ui import GlobalHotkeyManager, SubtitleOverlay, _create_tray_icon

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app_icon = _create_tray_icon()
    app.setWindowIcon(app_icon)

    control_center_holder: list[ControlCenterWindow] = []

    def _show_control_center() -> None:
        if control_center_holder:
            win = control_center_holder[0]
            win.showNormal()
            win.raise_()
            win.activateWindow()

    overlay = SubtitleOverlay(
        config=config,
        state=state,
        translator=translator,
        ocr_worker=ocr_worker,
        config_path=config_path,
        on_quit=_shutdown_workers,
        on_region_changed=ocr_worker.reset_diff_state,
        on_open_control_center=_show_control_center,
    )
    control_center = ControlCenterWindow(
        config=config,
        state=state,
        overlay=overlay,
        config_path=config_path,
        app_icon=app_icon,
        on_quit=_shutdown_workers,
    )
    control_center_holder.append(control_center)

    hotkeys = GlobalHotkeyManager(overlay.bridge)
    hotkeys.start()
    overlay.show()
    if not args.no_control_center:
        control_center.show()

    try:
        return app.exec()
    finally:
        hotkeys.stop()
        _shutdown_workers()


if __name__ == "__main__":
    raise SystemExit(main())
