"""Smart clipboard watcher for instant Ctrl+C translation onto the floating subtitle bar."""

from __future__ import annotations

import logging
import re
import threading
from typing import Optional

from .postprocess import clean_subtitle_text
from .state import AppState, TranscriptEntry
from .translator import TranslationEngine, TranslationError

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"^(?:https?|ftp|file)://\S+$", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"^[A-Za-z]:\\")
_UNIX_PATH_RE = re.compile(r"^/(?:home|usr|var|etc|opt|tmp|Users)/")


def should_translate_clipboard_text(text: str, max_length: int = 360) -> bool:
    """Filter out URLs, file paths, JSON blobs, huge pastes, and pure numbers."""
    cleaned = (text or "").strip()
    if len(cleaned) < 2 or len(cleaned) > max_length:
        return False
    if _URL_RE.match(cleaned) or _WIN_PATH_RE.match(cleaned) or _UNIX_PATH_RE.match(cleaned):
        return False
    if (cleaned.startswith("{") and cleaned.endswith("}")) or (
        cleaned.startswith("[") and cleaned.endswith("]")
    ):
        return False
    # Skip pure numeric/symbol strings.
    letters = re.findall(r"[A-Za-z\u3040-\u30ff\uac00-\ud7af\u4e00-\u9fff]", cleaned)
    return len(letters) >= 2


class ClipboardTranslator:
    """Translates copied text snippets onto the subtitle overlay when clipboard watch is enabled."""

    def __init__(self, state: AppState, translator: TranslationEngine) -> None:
        self.state = state
        self.translator = translator
        self._lock = threading.Lock()
        self._last_seen: str = ""

    def seed_current(self, text: str) -> None:
        """Record initial clipboard contents so enabling watch does not translate stale data."""
        with self._lock:
            self._last_seen = (text or "").strip()

    def handle_text(self, raw_text: str, pin_seconds: float = 7.0) -> Optional[TranscriptEntry]:
        """Process a newly copied clipboard string and push translation if eligible."""
        if not self.state.clipboard_enabled or self.state.paused:
            return None

        cleaned = clean_subtitle_text(raw_text, strip_player_noise=False)
        if not should_translate_clipboard_text(cleaned):
            return None

        with self._lock:
            if cleaned == self._last_seen:
                return None
            self._last_seen = cleaned

        try:
            translated = self.translator.translate(cleaned)
        except TranslationError as exc:
            logger.warning("Clipboard translation failed: %s", exc)
            return None

        if not translated:
            return None

        return self.state.add_entry(
            "clip",
            original=cleaned,
            translated=translated,
            pin_seconds=pin_seconds,
        )

    def handle_text_async(self, raw_text: str, pin_seconds: float = 7.0) -> None:
        threading.Thread(
            target=self.handle_text,
            args=(raw_text, pin_seconds),
            name="ClipboardTranslate",
            daemon=True,
        ).start()
