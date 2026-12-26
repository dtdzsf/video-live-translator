"""Application configuration loading, saving, presets, and defaults."""

from __future__ import annotations

import json
import os
import socket
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .presets import get_preset

DEFAULT_CONFIG_FILENAME = "config.json"


@dataclass
class AppConfig:
    """Persistent user configuration for Video Live Translator."""

    # Scene preset: "general" | "tech" | "anime" | "podcast"
    scene_preset: str = "general"

    # Translation backend: "free" | "gemini" | "openai_compat"
    translator_provider: str = "free"
    source_lang: str = "auto"
    target_lang: str = "zh-CN"
    skip_target_language: bool = True

    # Gemini API settings (used when translator_provider == "gemini")
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # OpenAI-compatible API settings (OpenAI, DeepSeek, Ollama, SiliconFlow, etc.)
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    # Real-time Audio Loopback + Whisper ASR settings
    audio_enabled: bool = True
    whisper_model: str = "small"
    whisper_device: str = "auto"  # "auto" | "cuda" | "cpu"
    whisper_compute_type: str = "auto"  # "auto" | "float16" | "int8"
    vad_rms_threshold: float = 0.012
    vad_silence_seconds: float = 0.65
    vad_max_chunk_seconds: float = 4.5
    vad_min_speech_seconds: float = 0.35
    audio_device_index: Optional[int] = None

    # Real-time Screen Region OCR settings
    ocr_enabled: bool = False
    ocr_interval_seconds: float = 0.65
    ocr_diff_threshold: float = 6.0
    ocr_text_similarity_threshold: float = 0.86
    ocr_region: Optional[dict[str, int]] = None
    ocr_ignore_patterns: list[str] = field(default_factory=list)

    # Optional Windows Native TTS read-aloud dubbing & Clipboard Watch
    tts_enabled: bool = False
    tts_rate: int = 2  # Windows SAPI rate: -10..10
    tts_volume: int = 85  # 0..100
    clipboard_enabled: bool = False

    # Built-in Antigravity MCP Server & Live Web Companion Dashboard
    mcp_enabled: bool = True
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 8765
    web_dashboard_enabled: bool = True
    allow_lan_dashboard: bool = False

    # Floating subtitle overlay appearance
    overlay_theme: str = "dark_glass"
    overlay_font_size: int = 18
    overlay_opacity: float = 0.88
    overlay_width: int = 900
    overlay_height: int = 160
    overlay_max_lines: int = 2
    overlay_show_original: bool = True
    overlay_click_through: bool = False

    # Session recording & storage directory
    save_session_jsonl: bool = True
    data_dir: str = "data"

    # Extra metadata / future extensions
    extra: dict[str, Any] = field(default_factory=dict)

    def resolved_gemini_api_key(self) -> str:
        return self.gemini_api_key.strip() or os.environ.get("GEMINI_API_KEY", "").strip()

    def resolved_openai_api_key(self) -> str:
        return self.openai_api_key.strip() or os.environ.get("OPENAI_API_KEY", "").strip()

    def effective_bind_host(self) -> str:
        return "0.0.0.0" if self.allow_lan_dashboard else self.mcp_host

    def mcp_endpoint_url(self) -> str:
        display_host = "127.0.0.1" if self.mcp_host == "0.0.0.0" else self.mcp_host
        return f"http://{display_host}:{self.mcp_port}/mcp"

    def dashboard_url(self, prefer_lan: bool = False) -> str:
        if prefer_lan and self.allow_lan_dashboard:
            lan_ip = detect_lan_ip()
            if lan_ip:
                return f"http://{lan_ip}:{self.mcp_port}/dashboard"
        display_host = "127.0.0.1" if self.mcp_host == "0.0.0.0" else self.mcp_host
        return f"http://{display_host}:{self.mcp_port}/dashboard"

    def apply_preset(self, preset_key: str) -> dict[str, Any]:
        preset = get_preset(preset_key)
        self.scene_preset = preset.key
        for k, v in preset.settings.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return dict(preset.settings)

    def resolved_data_dir(self, base_dir: Optional[Path] = None) -> Path:
        root = base_dir if base_dir is not None else Path.cwd()
        p = Path(self.data_dir)
        if not p.is_absolute():
            p = root / p
        p.mkdir(parents=True, exist_ok=True)
        return p

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)


def detect_lan_ip() -> Optional[str]:
    """Best-effort local LAN IPv4 lookup for mobile/tablet dashboard access."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        return ip if ip and not ip.startswith("127.") else None
    except OSError:
        return None
    finally:
        sock.close()


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Load config from JSON file, falling back to defaults if absent."""
    cfg_path = path if path is not None else Path.cwd() / DEFAULT_CONFIG_FILENAME
    if not cfg_path.exists():
        return AppConfig()
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return AppConfig.from_dict(data)
    except (OSError, json.JSONDecodeError):
        pass
    return AppConfig()


def save_config(config: AppConfig, path: Optional[Path] = None) -> Path:
    """Persist configuration to JSON file."""
    cfg_path = path if path is not None else Path.cwd() / DEFAULT_CONFIG_FILENAME
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(config.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cfg_path
