"""Vocabulary book persistence, English dictionary lookup, and Anki TSV export."""

from __future__ import annotations

import csv
import io
import json
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]


@dataclass
class VocabEntry:
    word: str
    meaning: str
    phonetic: str = ""
    part_of_speech: str = ""
    context_sentence: str = ""
    context_translation: str = ""
    notes: str = ""
    created_at: float = 0.0
    review_count: int = 0
    mastered: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["created_time"] = (
            datetime.fromtimestamp(self.created_at).strftime("%Y-%m-%d %H:%M")
            if self.created_at
            else ""
        )
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "VocabEntry":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in valid})


class VocabularyStore:
    """Thread-safe persistent vocabulary book backed by data/vocab.json."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._path = self.data_dir / "vocab.json"
        self._lock = threading.RLock()
        self._items: dict[str, VocabEntry] = self._load()

    def _load(self) -> dict[str, VocabEntry]:
        if not self._path.exists():
            return {}
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                items: dict[str, VocabEntry] = {}
                for row in raw:
                    if isinstance(row, dict) and row.get("word"):
                        entry = VocabEntry.from_dict(row)
                        items[entry.word.lower()] = entry
                return items
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        return {}

    def _save(self) -> None:
        with self._lock:
            payload = [
                asdict(item)
                for item in sorted(self._items.values(), key=lambda x: x.created_at, reverse=True)
            ]
        try:
            self._path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def upsert(
        self,
        word: str,
        meaning: str,
        *,
        phonetic: str = "",
        part_of_speech: str = "",
        context_sentence: str = "",
        context_translation: str = "",
        notes: str = "",
    ) -> VocabEntry:
        clean_word = (word or "").strip()
        if not clean_word:
            raise ValueError("单词不能为空")
        key = clean_word.lower()
        now = time.time()
        with self._lock:
            existing = self._items.get(key)
            if existing is not None:
                entry = VocabEntry(
                    word=clean_word,
                    meaning=meaning.strip() or existing.meaning,
                    phonetic=phonetic.strip() or existing.phonetic,
                    part_of_speech=part_of_speech.strip() or existing.part_of_speech,
                    context_sentence=context_sentence.strip() or existing.context_sentence,
                    context_translation=context_translation.strip() or existing.context_translation,
                    notes=notes.strip() or existing.notes,
                    created_at=existing.created_at or now,
                    review_count=existing.review_count + 1,
                    mastered=existing.mastered,
                )
            else:
                entry = VocabEntry(
                    word=clean_word,
                    meaning=meaning.strip(),
                    phonetic=phonetic.strip(),
                    part_of_speech=part_of_speech.strip(),
                    context_sentence=context_sentence.strip(),
                    context_translation=context_translation.strip(),
                    notes=notes.strip(),
                    created_at=now,
                    review_count=1,
                    mastered=False,
                )
            self._items[key] = entry
        self._save()
        return entry

    def record_review(self, word: str, mastered: bool) -> Optional[VocabEntry]:
        """Update flashcard quiz review count and mastered status for a vocabulary item."""
        key = (word or "").strip().lower()
        with self._lock:
            item = self._items.get(key)
            if item is None:
                return None
            item.review_count += 1
            item.mastered = bool(mastered)
        self._save()
        return item

    def remove(self, word: str) -> bool:
        key = (word or "").strip().lower()
        with self._lock:
            removed = self._items.pop(key, None) is not None
        if removed:
            self._save()
        return removed

    def list_entries(self, limit: int = 100, query: str = "") -> list[VocabEntry]:
        q = (query or "").strip().lower()
        with self._lock:
            items = sorted(self._items.values(), key=lambda x: x.created_at, reverse=True)
        if q:
            items = [
                it
                for it in items
                if q in it.word.lower()
                or q in it.meaning.lower()
                or q in it.context_sentence.lower()
                or q in it.notes.lower()
            ]
        return items[: max(0, int(limit))]

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def render_anki_tsv(self) -> str:
        """Render Anki-compatible tab-separated deck (Front, Back, Context, Tags)."""
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
        for item in self.list_entries(limit=10000):
            front = f"{item.word} {item.phonetic}".strip()
            pos_prefix = f"[{item.part_of_speech}] " if item.part_of_speech else ""
            back_parts = [f"{pos_prefix}{item.meaning}".strip()]
            if item.notes:
                back_parts.append(f"笔记: {item.notes}")
            back = "<br>".join(p for p in back_parts if p)

            ctx_parts = []
            if item.context_sentence:
                ctx_parts.append(item.context_sentence)
            if item.context_translation:
                ctx_parts.append(item.context_translation)
            context = "<br>".join(ctx_parts)
            writer.writerow([front, back, context, "video-live-translator"])
        return buf.getvalue()

    def export_anki_tsv(self, output_path: Optional[Path] = None) -> Path:
        if output_path is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.data_dir / "exports" / f"anki_vocab_{ts}.tsv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(self.render_anki_tsv(), encoding="utf-8")
        return output_path


def lookup_english_dictionary(word: str, timeout: float = 4.0) -> dict[str, Any]:
    """Fetch English phonetic IPA & concise definition from free dictionaryapi.dev."""
    clean = (word or "").strip().lower()
    if not clean or not clean.replace("-", "").isalpha():
        return {"word": clean, "phonetic": "", "part_of_speech": "", "definitions": []}

    url = f"https://api.dictionaryapi.dev/api/v2/entries/en/{urllib.parse.quote(clean)}"
    try:
        if httpx is not None:
            resp = httpx.get(url, timeout=timeout)
            if resp.status_code != 200:
                return {"word": clean, "phonetic": "", "part_of_speech": "", "definitions": []}
            data = resp.json()
        else:
            req = urllib.request.Request(url, headers={"User-Agent": "VideoLiveTranslator/0.2"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {"word": clean, "phonetic": "", "part_of_speech": "", "definitions": []}

    if not isinstance(data, list) or not data:
        return {"word": clean, "phonetic": "", "part_of_speech": "", "definitions": []}

    first = data[0]
    phonetic = str(first.get("phonetic") or "").strip()
    if not phonetic:
        for ph in first.get("phonetics") or []:
            txt = str(ph.get("text") or "").strip()
            if txt:
                phonetic = txt
                break

    part_of_speech = ""
    definitions: list[str] = []
    for meaning in first.get("meanings") or []:
        pos = str(meaning.get("partOfSpeech") or "").strip()
        if pos and not part_of_speech:
            part_of_speech = pos
        for d in (meaning.get("definitions") or [])[:2]:
            txt = str(d.get("definition") or "").strip()
            if txt:
                definitions.append(f"({pos}) {txt}" if pos else txt)
        if len(definitions) >= 3:
            break

    return {
        "word": clean,
        "phonetic": phonetic,
        "part_of_speech": part_of_speech,
        "definitions": definitions[:3],
    }
