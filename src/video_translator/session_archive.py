"""Historical JSONL session archive browser, cross-video global search, and export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from .exporter import render_html, render_markdown, render_srt
from .state import TranscriptEntry


def _parse_jsonl_entries(path: Path) -> list[TranscriptEntry]:
    entries: list[TranscriptEntry] = []
    if not path.exists():
        return entries
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                continue
            source = str(row.get("source") or "audio")
            if source not in ("audio", "ocr", "mcp", "clip"):
                source = "audio"
            entries.append(
                TranscriptEntry(
                    id=int(row.get("id") or (len(entries) + 1)),
                    timestamp=float(row.get("timestamp") or 0.0),
                    source=source,  # type: ignore[arg-type]
                    original=str(row.get("original") or ""),
                    translated=str(row.get("translated") or ""),
                )
            )
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        pass
    return entries


class SessionArchive:
    """Reads, searches, and exports historical watching sessions stored under data/sessions/."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.sessions_dir = data_dir / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def _safe_session_path(self, session_name: str) -> Path:
        clean = Path(session_name).name
        if not clean.endswith(".jsonl"):
            clean += ".jsonl"
        target = (self.sessions_dir / clean).resolve()
        if target.parent != self.sessions_dir.resolve():
            raise ValueError("非法会话文件名")
        return target

    def list_sessions(self, limit: int = 30) -> list[dict[str, Any]]:
        files = sorted(
            self.sessions_dir.glob("session_*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        summaries: list[dict[str, Any]] = []
        for f in files[: max(1, int(limit))]:
            entries = _parse_jsonl_entries(f)
            if not entries:
                continue
            duration = max(0.0, entries[-1].timestamp - entries[0].timestamp)
            summaries.append(
                {
                    "name": f.name,
                    "entry_count": len(entries),
                    "start_time": entries[0].time_str,
                    "end_time": entries[-1].time_str,
                    "duration_seconds": round(duration, 1),
                    "preview": entries[0].translated[:80] or entries[0].original[:80],
                    "size_bytes": f.stat().st_size,
                }
            )
        return summaries

    def load_session(self, session_name: str, limit: int = 300) -> list[TranscriptEntry]:
        path = self._safe_session_path(session_name)
        if not path.exists():
            raise FileNotFoundError(f"未找到历史会话: {session_name}")
        entries = _parse_jsonl_entries(path)
        return entries[-max(1, int(limit)) :]

    def search_all_sessions(self, query: str, limit: int = 40) -> list[dict[str, Any]]:
        """Full-text search across every saved watching session (long-term video memory)."""
        q = (query or "").strip().lower()
        if not q:
            return []
        files = sorted(
            self.sessions_dir.glob("session_*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        hits: list[dict[str, Any]] = []
        max_hits = max(1, int(limit))
        for f in files:
            for e in _parse_jsonl_entries(f):
                if q in e.original.lower() or q in e.translated.lower():
                    row = e.to_dict()
                    row["session"] = f.name
                    hits.append(row)
                    if len(hits) >= max_hits:
                        return hits
        return hits

    def export_historical_session(
        self,
        session_name: str,
        fmt: str = "markdown",
        output_path: Optional[Path] = None,
    ) -> Path:
        entries = self.load_session(session_name, limit=10000)
        norm = (fmt or "markdown").strip().lower()
        stem = Path(session_name).stem
        exports_dir = self.data_dir / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)

        if norm == "srt":
            target = output_path or (exports_dir / f"{stem}.srt")
            content = render_srt(entries, bilingual=True)
        elif norm in ("md", "markdown"):
            target = output_path or (exports_dir / f"{stem}.md")
            content = render_markdown(entries, [], [], {}, title=f"历史视频笔记 ({stem})")
        elif norm == "html":
            target = output_path or (exports_dir / f"{stem}.html")
            content = render_html(entries, [], [], {}, title=f"历史视频复盘 ({stem})")
        else:
            raise ValueError(f"不支持的格式 '{fmt}'，可选: markdown, srt, html")

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target
