"""Scene presets optimizing VAD, OCR, and overlay styling for different video types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ScenePreset:
    key: str
    name: str
    description: str
    settings: dict[str, Any]


SCENE_PRESETS: dict[str, ScenePreset] = {
    "general": ScenePreset(
        key="general",
        name="通用视频",
        description="均衡延迟与准确度，适合 YouTube、B站、纪录片与综合视频",
        settings={
            "audio_enabled": True,
            "vad_rms_threshold": 0.012,
            "vad_silence_seconds": 0.65,
            "vad_max_chunk_seconds": 4.5,
            "ocr_interval_seconds": 0.65,
            "ocr_diff_threshold": 6.0,
            "overlay_theme": "dark_glass",
            "overlay_max_lines": 2,
        },
    ),
    "tech": ScenePreset(
        key="tech",
        name="技术教程 / PPT / 代码",
        description="强化画面文字捕获灵敏度，保留代码标识符与专业术语",
        settings={
            "audio_enabled": True,
            "ocr_enabled": True,
            "vad_rms_threshold": 0.011,
            "vad_silence_seconds": 0.75,
            "vad_max_chunk_seconds": 5.2,
            "ocr_interval_seconds": 0.55,
            "ocr_diff_threshold": 4.5,
            "overlay_theme": "warm_slate",
            "overlay_max_lines": 3,
        },
    ),
    "anime": ScenePreset(
        key="anime",
        name="动漫 / 番剧 / 电影",
        description="快速切句应对快节奏台词，高频检测硬字幕，影院高对比字幕风格",
        settings={
            "audio_enabled": True,
            "vad_rms_threshold": 0.014,
            "vad_silence_seconds": 0.45,
            "vad_max_chunk_seconds": 3.5,
            "ocr_interval_seconds": 0.40,
            "ocr_diff_threshold": 5.0,
            "overlay_theme": "cinema_gold",
            "overlay_max_lines": 2,
        },
    ),
    "podcast": ScenePreset(
        key="podcast",
        name="播客 / 直播 / 英文会议",
        description="专注系统音频连续长句听译，关闭画面 OCR 节省资源",
        settings={
            "audio_enabled": True,
            "ocr_enabled": False,
            "vad_rms_threshold": 0.010,
            "vad_silence_seconds": 0.85,
            "vad_max_chunk_seconds": 6.0,
            "overlay_theme": "dark_glass",
            "overlay_max_lines": 3,
        },
    ),
}


OVERLAY_THEMES: dict[str, dict[str, str]] = {
    "dark_glass": {
        "name": "极夜玻璃",
        "card_bg": "rgba(14, 18, 28, {alpha})",
        "border": "rgba(255, 255, 255, 38)",
        "orig_color": "#CBD5E1",
        "trans_color": "#FFFFFF",
        "accent": "#93C5FD",
    },
    "cinema_gold": {
        "name": "影院黑底金字",
        "card_bg": "rgba(8, 8, 10, {alpha})",
        "border": "rgba(250, 204, 21, 75)",
        "orig_color": "#D4D4D8",
        "trans_color": "#FDE047",
        "accent": "#FACC15",
    },
    "transparent_sub": {
        "name": "极简通透字幕",
        "card_bg": "rgba(0, 0, 0, {alpha_low})",
        "border": "rgba(255, 255, 255, 18)",
        "orig_color": "#E2E8F0",
        "trans_color": "#FFFFFF",
        "accent": "#38BDF8",
    },
    "warm_slate": {
        "name": "护眼柔暗",
        "card_bg": "rgba(28, 32, 42, {alpha})",
        "border": "rgba(148, 163, 184, 50)",
        "orig_color": "#CBD5E1",
        "trans_color": "#F8FAFC",
        "accent": "#34D399",
    },
}


def list_presets() -> list[dict[str, Any]]:
    return [
        {
            "key": p.key,
            "name": p.name,
            "description": p.description,
            "settings": dict(p.settings),
        }
        for p in SCENE_PRESETS.values()
    ]


def get_preset(key: str) -> ScenePreset:
    normalized = (key or "").strip().lower()
    if normalized not in SCENE_PRESETS:
        valid = ", ".join(SCENE_PRESETS.keys())
        raise ValueError(f"未知场景预设 '{key}'，可选值: {valid}")
    return SCENE_PRESETS[normalized]
