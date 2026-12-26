"""Subtitle text cleaning, watermark/timecode noise filtering, and language heuristics."""

from __future__ import annotations

import re
from typing import Iterable, Optional

# Unambiguous video player overlay noise (case-insensitive): timecodes, resolutions, playback speeds
_CASE_INSENSITIVE_NOISE_PATTERNS = [
    r"\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*/\s*\d{1,2}:\d{2}(?::\d{2})?)?\b",
    r"\b(?:480|720|1080|1440|2160)p(?:\d{2})?\b",
    r"\b(?:0\.\d+|1\.\d+|2\.0)x\b",
]

# Strict uppercase-only player badges so normal words like "live" or "auto" are never stripped
_UPPERCASE_BADGE_PATTERNS = [
    r"\b(?:HD|FHD|UHD|4K|8K)\b",
]

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_JAPANESE_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_KOREAN_RE = re.compile(r"[\uac00-\ud7af]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def clean_subtitle_text(
    text: str,
    ignore_patterns: Optional[Iterable[str]] = None,
    strip_player_noise: bool = True,
) -> str:
    """Normalize whitespace, strip player timecodes/watermarks, and clean punctuation."""
    if not text:
        return ""

    cleaned = text.replace("\r", " ").replace("\n", " ")

    if strip_player_noise:
        for pat in _CASE_INSENSITIVE_NOISE_PATTERNS:
            cleaned = re.sub(pat, " ", cleaned, flags=re.IGNORECASE)
        for pat in _UPPERCASE_BADGE_PATTERNS:
            cleaned = re.sub(pat, " ", cleaned)

    if ignore_patterns:
        for custom_pat in ignore_patterns:
            pat_str = (custom_pat or "").strip()
            if not pat_str:
                continue
            try:
                cleaned = re.sub(pat_str, " ", cleaned, flags=re.IGNORECASE)
            except re.error:
                # Fall back to literal substring removal if user typed invalid regex.
                cleaned = cleaned.replace(pat_str, " ")

    # Collapse repeated spaces and trim stray edge bullets/pipes.
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = cleaned.strip("|•·_- ")
    return cleaned


def is_already_target_language(text: str, target_lang: str) -> bool:
    """Fast heuristic to skip translating text that is already predominantly in target language."""
    if not text or not target_lang:
        return False

    letters = re.findall(r"[\w]", text, flags=re.UNICODE)
    letters = [ch for ch in letters if not ch.isdigit() and ch != "_"]
    if len(letters) < 4:
        return False

    tl = target_lang.strip().lower()
    total = float(len(letters))
    cjk_count = len(_CJK_RE.findall(text))
    kana_count = len(_JAPANESE_KANA_RE.findall(text))
    ko_count = len(_KOREAN_RE.findall(text))
    latin_count = len(_LATIN_RE.findall(text))

    if tl.startswith("zh"):
        # Chinese target: high CJK ratio and no Japanese kana.
        return (cjk_count / total) >= 0.65 and kana_count == 0
    if tl.startswith("en"):
        return (latin_count / total) >= 0.85
    if tl.startswith("ja"):
        return ((cjk_count + kana_count) / total) >= 0.65 and kana_count > 0
    if tl.startswith("ko"):
        return (ko_count / total) >= 0.65
    return False


def extract_candidate_words(text: str, min_len: int = 3) -> list[str]:
    """Extract clean English/Latin candidate vocabulary words from a subtitle line."""
    if not text:
        return []
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9'\-]{1,}", text)
    seen: set[str] = set()
    result: list[str] = []
    for tok in tokens:
        clean = tok.strip("'-")
        if len(clean) < min_len:
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            result.append(clean)
    return result
