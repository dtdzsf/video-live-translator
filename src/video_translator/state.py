"""Thread-safe shared runtime state across Audio ASR, Screen OCR, UI, Web Dashboard, and MCP."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from .config import AppConfig
from .glossary_packs import get_glossary_pack
from .vocab import VocabularyStore

SourceType = Literal["audio", "ocr", "mcp", "clip"]


@dataclass(frozen=True)
class Region:
    """Screen capture bounding box in physical pixels."""

    left: int
    top: int
    width: int
    height: int

    def to_dict(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }

    @classmethod
    def from_dict(cls, data: Optional[dict[str, Any]]) -> Optional["Region"]:
        if not data:
            return None
        try:
            left = int(data["left"])
            top = int(data["top"])
            width = int(data["width"])
            height = int(data["height"])
        except (KeyError, TypeError, ValueError):
            return None
        if width <= 4 or height <= 4:
            return None
        return cls(left=left, top=top, width=width, height=height)


@dataclass(frozen=True)
class TranscriptEntry:
    """Single translated subtitle / caption item."""

    id: int
    timestamp: float
    source: SourceType
    original: str
    translated: str
    pinned_until: float = 0.0

    @property
    def time_str(self) -> str:
        return datetime.fromtimestamp(self.timestamp).strftime("%H:%M:%S")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "time": self.time_str,
            "source": self.source,
            "original": self.original,
            "translated": self.translated,
        }


@dataclass(frozen=True)
class BookmarkEntry:
    """Bookmarked video highlight with surrounding subtitle context."""

    id: int
    timestamp: float
    entry_id: Optional[int]
    original: str
    translated: str
    note: str = ""
    context: tuple[str, ...] = ()

    @property
    def time_str(self) -> str:
        return datetime.fromtimestamp(self.timestamp).strftime("%H:%M:%S")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "time": self.time_str,
            "entry_id": self.entry_id,
            "original": self.original,
            "translated": self.translated,
            "note": self.note,
            "context": list(self.context),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BookmarkEntry":
        return cls(
            id=int(raw["id"]),
            timestamp=float(raw.get("timestamp", time.time())),
            entry_id=int(raw["entry_id"]) if raw.get("entry_id") is not None else None,
            original=str(raw.get("original", "")),
            translated=str(raw.get("translated", "")),
            note=str(raw.get("note", "")),
            context=tuple(str(x) for x in (raw.get("context") or [])),
        )


EntryListener = Callable[[TranscriptEntry], None]
StatusListener = Callable[[dict[str, Any]], None]
AudioLevelListener = Callable[[float], None]


class AppState:
    """Central thread-safe state shared by capture workers, UI, Web Dashboard, and MCP server."""

    def __init__(
        self,
        config: AppConfig,
        data_dir: Optional[Path] = None,
        max_history: int = 2000,
    ) -> None:
        self.config = config
        self.data_dir = data_dir if data_dir is not None else config.resolved_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._glossary_path = self.data_dir / "glossary.json"
        self._bookmarks_path = self.data_dir / "bookmarks.json"
        self._sessions_dir = self.data_dir / "sessions"
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self.session_file = self._sessions_dir / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

        self.vocab = VocabularyStore(self.data_dir)

        self._lock = threading.RLock()
        self._new_entry_cv = threading.Condition(self._lock)

        self._entries: deque[TranscriptEntry] = deque(maxlen=max_history)
        self._next_id = 1
        self._glossary: dict[str, str] = self._load_glossary()
        self._bookmarks: list[BookmarkEntry] = self._load_bookmarks()
        self._next_bookmark_id = (max((b.id for b in self._bookmarks), default=0) + 1)
        self._ocr_region: Optional[Region] = Region.from_dict(config.ocr_region)

        self._audio_enabled: bool = config.audio_enabled
        self._ocr_enabled: bool = config.ocr_enabled
        self._tts_enabled: bool = config.tts_enabled
        self._clipboard_enabled: bool = config.clipboard_enabled
        self._paused: bool = False
        self._click_through: bool = config.overlay_click_through

        self._audio_status: str = "待启动"
        self._ocr_status: str = "未框选区域" if self._ocr_region is None else "待启动"
        self._mcp_status: str = "待启动"
        self._audio_level: float = 0.0
        self._latest_screenshot_path: Optional[str] = None
        self._started_at: float = time.time()
        self._overlay_pinned_until: float = 0.0

        self._entry_listeners: list[EntryListener] = []
        self._status_listeners: list[StatusListener] = []
        self._audio_level_listeners: list[AudioLevelListener] = []

    # ------------------------------------------------------------------
    # Listener registration
    # ------------------------------------------------------------------
    def subscribe_entries(self, callback: EntryListener) -> None:
        with self._lock:
            self._entry_listeners.append(callback)

    def unsubscribe_entries(self, callback: EntryListener) -> None:
        with self._lock:
            self._entry_listeners = [cb for cb in self._entry_listeners if cb is not callback]

    def subscribe_status(self, callback: StatusListener) -> None:
        with self._lock:
            self._status_listeners.append(callback)

    def subscribe_audio_level(self, callback: AudioLevelListener) -> None:
        with self._lock:
            self._audio_level_listeners.append(callback)

    def _notify_status(self) -> None:
        snapshot = self.get_status_snapshot()
        with self._lock:
            listeners = list(self._status_listeners)
        for cb in listeners:
            try:
                cb(snapshot)
            except Exception:
                pass

    def update_audio_level(self, rms: float) -> None:
        """Update normalized live audio level [0.0, 1.0] for UI/dashboard meter."""
        level = max(0.0, min(1.0, float(rms) * 8.0))
        with self._lock:
            self._audio_level = level
            listeners = list(self._audio_level_listeners)
        for cb in listeners:
            try:
                cb(level)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Transcript entries, search, JSONL recording & long-poll
    # ------------------------------------------------------------------
    def add_entry(
        self,
        source: SourceType,
        original: str,
        translated: str,
        pin_seconds: float = 0.0,
    ) -> TranscriptEntry:
        """Record a new subtitle entry, persist to session JSONL, and notify listeners."""
        now = time.time()
        pin_until = now + pin_seconds if pin_seconds > 0 else 0.0
        with self._new_entry_cv:
            entry = TranscriptEntry(
                id=self._next_id,
                timestamp=now,
                source=source,
                original=original.strip(),
                translated=translated.strip(),
                pinned_until=pin_until,
            )
            self._next_id += 1
            self._entries.append(entry)
            if pin_until > self._overlay_pinned_until:
                self._overlay_pinned_until = pin_until
            self._new_entry_cv.notify_all()
            listeners = list(self._entry_listeners)

        if self.config.save_session_jsonl:
            self._append_session_jsonl(entry)

        for cb in listeners:
            try:
                cb(entry)
            except Exception:
                pass
        return entry

    def _append_session_jsonl(self, entry: TranscriptEntry) -> None:
        try:
            with self.session_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        except OSError:
            pass

    def is_overlay_pinned(self) -> bool:
        with self._lock:
            return time.time() < self._overlay_pinned_until

    def get_all_entries(self, source: str = "all") -> list[TranscriptEntry]:
        with self._lock:
            items = list(self._entries)
        if source != "all":
            items = [e for e in items if e.source == source]
        return items

    def get_recent_entries(
        self,
        count: int = 15,
        source: str = "all",
    ) -> list[TranscriptEntry]:
        items = self.get_all_entries(source=source)
        if count <= 0:
            return []
        return items[-count:]

    def get_entries_since(self, minutes: float, source: str = "all") -> list[TranscriptEntry]:
        cutoff = time.time() - max(0.1, float(minutes)) * 60.0
        return [e for e in self.get_all_entries(source=source) if e.timestamp >= cutoff]

    def search_entries(
        self,
        query: str,
        source: str = "all",
        limit: int = 30,
    ) -> list[TranscriptEntry]:
        q = (query or "").strip().lower()
        items = self.get_all_entries(source=source)
        if q:
            items = [
                e
                for e in items
                if q in e.original.lower() or q in e.translated.lower()
            ]
        return items[-max(1, int(limit)) :]

    def get_entry_by_id(self, entry_id: int) -> Optional[TranscriptEntry]:
        with self._lock:
            for e in self._entries:
                if e.id == entry_id:
                    return e
        return None

    def get_recent_context_pairs(self, limit: int = 4) -> list[tuple[str, str]]:
        """Return recent (original, translated) pairs for context-aware LLM translation."""
        entries = self.get_recent_entries(count=limit * 2)
        pairs: list[tuple[str, str]] = []
        for item in entries:
            if item.original and item.translated:
                pairs.append((item.original, item.translated))
        return pairs[-limit:]

    def get_latest_id(self) -> int:
        with self._lock:
            return self._entries[-1].id if self._entries else 0

    def wait_for_new_entry(
        self,
        after_id: int = 0,
        timeout: float = 25.0,
        source: str = "all",
    ) -> Optional[TranscriptEntry]:
        """Block until a new entry with id > after_id arrives or timeout expires."""
        deadline = time.monotonic() + max(0.1, timeout)
        with self._new_entry_cv:
            while True:
                for entry in self._entries:
                    if entry.id > after_id and (source == "all" or entry.source == source):
                        return entry
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._new_entry_cv.wait(timeout=remaining)

    def clear_history(self) -> None:
        with self._lock:
            self._entries.clear()
        self._notify_status()

    # ------------------------------------------------------------------
    # Bookmarks / Highlights management (persisted to bookmarks.json)
    # ------------------------------------------------------------------
    def _load_bookmarks(self) -> list[BookmarkEntry]:
        if not self._bookmarks_path.exists():
            return []
        try:
            raw = json.loads(self._bookmarks_path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [BookmarkEntry.from_dict(r) for r in raw if isinstance(r, dict) and "id" in r]
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            pass
        return []

    def _save_bookmarks(self) -> None:
        with self._lock:
            payload = [asdict(b) for b in self._bookmarks]
        try:
            self._bookmarks_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def add_bookmark(
        self,
        note: str = "",
        entry_id: Optional[int] = None,
    ) -> BookmarkEntry:
        """Bookmark a specific subtitle entry (or latest entry) with surrounding context."""
        with self._lock:
            entries_list = list(self._entries)
            target_idx: Optional[int] = None
            if entry_id is not None:
                for idx, item in enumerate(entries_list):
                    if item.id == entry_id:
                        target_idx = idx
                        break
            elif entries_list:
                target_idx = len(entries_list) - 1

            if target_idx is not None:
                target = entries_list[target_idx]
                start = max(0, target_idx - 2)
                end = min(len(entries_list), target_idx + 2)
                ctx = tuple(
                    f"[{e.time_str}] {e.original} => {e.translated}"
                    for e in entries_list[start:end]
                )
                bm = BookmarkEntry(
                    id=self._next_bookmark_id,
                    timestamp=time.time(),
                    entry_id=target.id,
                    original=target.original,
                    translated=target.translated,
                    note=note.strip(),
                    context=ctx,
                )
            else:
                bm = BookmarkEntry(
                    id=self._next_bookmark_id,
                    timestamp=time.time(),
                    entry_id=None,
                    original="",
                    translated=note.strip() or "(空高光标记)",
                    note=note.strip(),
                    context=(),
                )
            self._next_bookmark_id += 1
            self._bookmarks.append(bm)
        self._save_bookmarks()
        self._notify_status()
        return bm

    def list_bookmarks(self, limit: int = 50) -> list[BookmarkEntry]:
        with self._lock:
            return list(reversed(self._bookmarks))[: max(0, int(limit))]

    def remove_bookmark(self, bookmark_id: int) -> bool:
        with self._lock:
            before = len(self._bookmarks)
            self._bookmarks = [b for b in self._bookmarks if b.id != bookmark_id]
            removed = len(self._bookmarks) < before
        if removed:
            self._save_bookmarks()
            self._notify_status()
        return removed

    # ------------------------------------------------------------------
    # Glossary management (persisted to glossary.json)
    # ------------------------------------------------------------------
    def _load_glossary(self) -> dict[str, str]:
        if not self._glossary_path.exists():
            return {}
        try:
            data = json.loads(self._glossary_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip()}
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_glossary(self) -> None:
        with self._lock:
            payload = dict(self._glossary)
        try:
            self._glossary_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def get_glossary(self) -> dict[str, str]:
        with self._lock:
            return dict(self._glossary)

    def set_glossary_term(self, term: str, translation: str) -> dict[str, str]:
        clean_term = term.strip()
        clean_trans = translation.strip()
        if not clean_term or not clean_trans:
            raise ValueError("术语和译文均不能为空")
        with self._lock:
            self._glossary[clean_term] = clean_trans
        self._save_glossary()
        self._notify_status()
        return self.get_glossary()

    def remove_glossary_term(self, term: str) -> bool:
        clean_term = term.strip()
        with self._lock:
            removed = self._glossary.pop(clean_term, None) is not None
        if removed:
            self._save_glossary()
            self._notify_status()
        return removed

    def merge_glossary_pack(self, pack_key: str) -> dict[str, Any]:
        """Merge a curated domain glossary pack into active glossary without losing custom terms."""
        pack = get_glossary_pack(pack_key)
        added = 0
        with self._lock:
            for k, v in pack.terms.items():
                if k not in self._glossary:
                    added += 1
                self._glossary[k] = v
            total = len(self._glossary)
        self._save_glossary()
        self._notify_status()
        return {"pack": pack.key, "name": pack.name, "added": added, "total_terms": total}

    # ------------------------------------------------------------------
    # Capture toggles, scene presets, OCR region & status
    # ------------------------------------------------------------------
    @property
    def audio_enabled(self) -> bool:
        with self._lock:
            return self._audio_enabled

    @property
    def ocr_enabled(self) -> bool:
        with self._lock:
            return self._ocr_enabled

    @property
    def tts_enabled(self) -> bool:
        with self._lock:
            return self._tts_enabled

    @property
    def clipboard_enabled(self) -> bool:
        with self._lock:
            return self._clipboard_enabled

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def click_through(self) -> bool:
        with self._lock:
            return self._click_through

    def set_controls(
        self,
        audio_enabled: Optional[bool] = None,
        ocr_enabled: Optional[bool] = None,
        paused: Optional[bool] = None,
        tts_enabled: Optional[bool] = None,
        click_through: Optional[bool] = None,
        clipboard_enabled: Optional[bool] = None,
    ) -> dict[str, Any]:
        with self._lock:
            if audio_enabled is not None:
                self._audio_enabled = bool(audio_enabled)
                self.config.audio_enabled = self._audio_enabled
            if ocr_enabled is not None:
                self._ocr_enabled = bool(ocr_enabled)
                self.config.ocr_enabled = self._ocr_enabled
            if paused is not None:
                self._paused = bool(paused)
            if tts_enabled is not None:
                self._tts_enabled = bool(tts_enabled)
                self.config.tts_enabled = self._tts_enabled
            if click_through is not None:
                self._click_through = bool(click_through)
                self.config.overlay_click_through = self._click_through
            if clipboard_enabled is not None:
                self._clipboard_enabled = bool(clipboard_enabled)
                self.config.clipboard_enabled = self._clipboard_enabled
        self._notify_status()
        return self.get_status_snapshot()

    def apply_scene_preset(self, preset_key: str) -> dict[str, Any]:
        """Apply a named scene preset to config and live capture toggles."""
        applied = self.config.apply_preset(preset_key)
        with self._lock:
            if "audio_enabled" in applied:
                self._audio_enabled = bool(applied["audio_enabled"])
            if "ocr_enabled" in applied:
                # Only auto-enable OCR if a region is already selected.
                if applied["ocr_enabled"] and self._ocr_region is not None:
                    self._ocr_enabled = True
                elif not applied["ocr_enabled"]:
                    self._ocr_enabled = False
        self._notify_status()
        return self.get_status_snapshot()

    def toggle_pause(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            state = self._paused
        self._notify_status()
        return state

    def toggle_click_through(self) -> bool:
        with self._lock:
            self._click_through = not self._click_through
            self.config.overlay_click_through = self._click_through
            val = self._click_through
        self._notify_status()
        return val

    def set_ocr_region(self, region: Optional[Region], auto_enable: bool = True) -> None:
        with self._lock:
            self._ocr_region = region
            self.config.ocr_region = region.to_dict() if region else None
            if region is not None and auto_enable:
                self._ocr_enabled = True
                self.config.ocr_enabled = True
        self._notify_status()

    def get_ocr_region(self) -> Optional[Region]:
        with self._lock:
            return self._ocr_region

    def set_component_status(
        self,
        *,
        audio: Optional[str] = None,
        ocr: Optional[str] = None,
        mcp: Optional[str] = None,
    ) -> None:
        with self._lock:
            if audio is not None:
                self._audio_status = audio
            if ocr is not None:
                self._ocr_status = ocr
            if mcp is not None:
                self._mcp_status = mcp
        self._notify_status()

    def set_latest_screenshot(self, path: str) -> None:
        with self._lock:
            self._latest_screenshot_path = path

    def get_latest_screenshot(self) -> Optional[str]:
        with self._lock:
            return self._latest_screenshot_path

    def get_status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "scene_preset": self.config.scene_preset,
                "overlay_theme": self.config.overlay_theme,
                "audio_enabled": self._audio_enabled,
                "ocr_enabled": self._ocr_enabled,
                "tts_enabled": self._tts_enabled,
                "clipboard_enabled": self._clipboard_enabled,
                "paused": self._paused,
                "click_through": self._click_through,
                "audio_status": self._audio_status,
                "audio_level": round(self._audio_level, 3),
                "ocr_status": self._ocr_status,
                "mcp_status": self._mcp_status,
                "mcp_url": self.config.mcp_endpoint_url() if self.config.mcp_enabled else None,
                "dashboard_url": self.config.dashboard_url() if self.config.web_dashboard_enabled else None,
                "lan_dashboard_url": (
                    self.config.dashboard_url(prefer_lan=True)
                    if self.config.web_dashboard_enabled and self.config.allow_lan_dashboard
                    else None
                ),
                "translator_provider": self.config.translator_provider,
                "target_lang": self.config.target_lang,
                "ocr_region": self._ocr_region.to_dict() if self._ocr_region else None,
                "glossary_count": len(self._glossary),
                "vocab_count": self.vocab.count(),
                "bookmark_count": len(self._bookmarks),
                "history_count": len(self._entries),
                "latest_entry_id": self._entries[-1].id if self._entries else 0,
                "latest_screenshot_path": self._latest_screenshot_path,
                "session_file": str(self.session_file),
                "uptime_seconds": round(time.time() - self._started_at, 1),
            }
