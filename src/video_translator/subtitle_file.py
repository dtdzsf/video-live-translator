"""Batch bilingual subtitle file translator (.srt/.vtt) and offline video/audio transcription."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .config import AppConfig
from .exporter import _format_srt_time
from .translator import TranslationEngine, TranslationError

_CUE_TIMING_RE = re.compile(
    r"(?P<start>(?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{3})\s*-->\s*(?P<end>(?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{3})"
)


@dataclass
class SubtitleCue:
    index: int
    start: str
    end: str
    text: str


def _normalize_srt_timestamp(ts: str) -> str:
    clean = ts.strip().replace(".", ",")
    parts = clean.split(":")
    if len(parts) == 2:
        clean = f"00:{clean}"
    elif len(parts) == 3 and len(parts[0]) == 1:
        clean = f"0{clean}"
    return clean


def parse_subtitle_content(content: str) -> list[SubtitleCue]:
    """Parse SubRip (.srt) or WebVTT (.vtt) text into structured SubtitleCue entries."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    blocks = re.split(r"\n\s*\n", normalized)
    cues: list[SubtitleCue] = []

    for block in blocks:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines or lines[0].upper().startswith(("WEBVTT", "NOTE", "STYLE")):
            continue

        timing_idx: Optional[int] = None
        match = None
        for i, line in enumerate(lines[:2]):
            m = _CUE_TIMING_RE.search(line)
            if m:
                timing_idx = i
                match = m
                break
        if timing_idx is None or match is None:
            continue

        body_lines = lines[timing_idx + 1 :]
        # Strip simple HTML/VTT styling tags like <i>, <b>, <c.color>
        raw_text = " ".join(re.sub(r"<[^>]+>", "", ln).strip() for ln in body_lines).strip()
        if not raw_text:
            continue

        cues.append(
            SubtitleCue(
                index=len(cues) + 1,
                start=_normalize_srt_timestamp(match.group("start")),
                end=_normalize_srt_timestamp(match.group("end")),
                text=raw_text,
            )
        )
    return cues


def translate_subtitle_file(
    input_path: Path,
    translator: TranslationEngine,
    output_path: Optional[Path] = None,
    bilingual: bool = True,
    on_progress: Optional[Callable[[int, int], None]] = None,
) -> dict[str, Any]:
    """Batch-translate an .srt or .vtt subtitle file into a bilingual .srt file."""
    src = Path(input_path).expanduser().resolve()
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"找不到字幕文件: {src}")

    content = src.read_text(encoding="utf-8", errors="replace")
    cues = parse_subtitle_content(content)
    if not cues:
        raise ValueError(f"未能从 {src.name} 解析出有效字幕条目")

    out = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else src.with_name(f"{src.stem}.bilingual.srt")
    )

    srt_blocks: list[str] = []
    failed_count = 0
    total = len(cues)

    for idx, cue in enumerate(cues, start=1):
        try:
            translated = translator.translate(cue.text)
        except TranslationError:
            translated = cue.text
            failed_count += 1

        lines = [str(idx), f"{cue.start} --> {cue.end}"]
        if bilingual and translated != cue.text:
            lines.append(translated)
            lines.append(cue.text)
        else:
            lines.append(translated)
        srt_blocks.append("\n".join(lines))
        if on_progress is not None:
            on_progress(idx, total)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")
    return {
        "ok": True,
        "input_path": str(src),
        "output_path": str(out),
        "cue_count": total,
        "failed_count": failed_count,
        "bilingual": bilingual,
    }


def transcribe_media_file(
    media_path: Path,
    config: AppConfig,
    translator: TranslationEngine,
    output_path: Optional[Path] = None,
    bilingual: bool = True,
) -> dict[str, Any]:
    """Offline transcribe a local video/audio file with faster-whisper and emit a bilingual .srt."""
    src = Path(media_path).expanduser().resolve()
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"找不到音视频文件: {src}")

    from .audio_asr import register_windows_cuda_dlls

    register_windows_cuda_dlls()
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    device = config.whisper_device
    compute_type = config.whisper_compute_type
    if device == "auto":
        device = "cpu"
        try:
            import ctranslate2  # type: ignore[import-not-found]

            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
        except Exception:
            device = "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"

    models_dir = config.resolved_data_dir() / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model = WhisperModel(
        config.whisper_model,
        device=device,
        compute_type=compute_type,
        download_root=str(models_dir),
    )
    src_lang = None if config.source_lang in ("", "auto") else config.source_lang
    segments, info = model.transcribe(str(src), language=src_lang, vad_filter=True)

    out = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else src.with_suffix(".bilingual.srt")
    )

    srt_blocks: list[str] = []
    idx = 0
    for seg in segments:
        orig = (seg.text or "").strip()
        if not orig:
            continue
        idx += 1
        try:
            trans = translator.translate(orig)
        except TranslationError:
            trans = orig
        start_s = _format_srt_time(float(seg.start))
        end_s = _format_srt_time(float(seg.end))
        lines = [str(idx), f"{start_s} --> {end_s}"]
        if bilingual and trans != orig:
            lines.append(trans)
            lines.append(orig)
        else:
            lines.append(trans)
        srt_blocks.append("\n".join(lines))

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(srt_blocks) + ("\n" if srt_blocks else ""), encoding="utf-8")
    return {
        "ok": True,
        "input_path": str(src),
        "output_path": str(out),
        "detected_language": getattr(info, "language", None),
        "segment_count": idx,
        "bilingual": bilingual,
    }
