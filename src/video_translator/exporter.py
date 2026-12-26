"""Export bilingual video sessions to SRT subtitles, Markdown study notes, HTML report, or Anki TSV."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Optional

from .state import AppState, BookmarkEntry, TranscriptEntry
from .vocab import VocabEntry


def _format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    secs = rem // 1000
    ms = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def render_srt(entries: list[TranscriptEntry], bilingual: bool = True) -> str:
    """Render timestamped entries as a valid SubRip (.srt) file relative to session start."""
    if not entries:
        return ""

    base_ts = entries[0].timestamp
    blocks: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        start_sec = max(0.0, entry.timestamp - base_ts)
        if idx < len(entries):
            next_start = max(start_sec + 0.5, entries[idx].timestamp - base_ts)
            end_sec = min(start_sec + 4.5, max(start_sec + 1.2, next_start - 0.1))
        else:
            end_sec = start_sec + 3.5

        lines = [str(idx), f"{_format_srt_time(start_sec)} --> {_format_srt_time(end_sec)}"]
        if bilingual and entry.original:
            lines.append(entry.translated)
            lines.append(entry.original)
        else:
            lines.append(entry.translated or entry.original)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def render_markdown(
    entries: list[TranscriptEntry],
    bookmarks: list[BookmarkEntry],
    vocab: list[VocabEntry],
    glossary: dict[str, str],
    title: Optional[str] = None,
    summary_text: str = "",
) -> str:
    """Render a structured Markdown study note for the video watching session."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    heading = title or f"视频实时翻译笔记 ({now_str})"

    out: list[str] = [
        f"# {heading}",
        "",
        f"- 导出时间: `{now_str}`",
        f"- 字幕总数: `{len(entries)}` | 高光收藏: `{len(bookmarks)}` | 生词本: `{len(vocab)}` | 术语表: `{len(glossary)}`",
        "",
    ]

    if summary_text.strip():
        out.extend(["## 核心摘要", "", summary_text.strip(), ""])

    if bookmarks:
        out.extend(["## 高光收藏时刻", ""])
        for bm in bookmarks:
            note_suffix = f" — *{bm.note}*" if bm.note else ""
            out.append(f"- **[{bm.time_str}]** {bm.translated}{note_suffix}")
            if bm.original:
                out.append(f"  - 原文: {bm.original}")
        out.append("")

    if vocab:
        out.extend(
            [
                "## 生词本",
                "",
                "| 单词 | 音标 | 释义 | 视频语境例句 |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for v in vocab:
            word_esc = v.word.replace("|", "\\|")
            ph_esc = v.phonetic.replace("|", "\\|")
            mean_esc = v.meaning.replace("|", "\\|")
            ctx_esc = v.context_sentence.replace("|", "\\|")
            out.append(f"| **{word_esc}** | {ph_esc} | {mean_esc} | {ctx_esc} |")
        out.append("")

    if glossary:
        out.extend(["## 专业术语表", ""])
        for term, trans in sorted(glossary.items()):
            out.append(f"- `{term}` → {trans}")
        out.append("")

    out.extend(
        [
            "## 完整双语时间线",
            "",
            "| 时间 | 来源 | 原文 | 译文 |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    badge = {"audio": "语音", "ocr": "画面", "mcp": "反重力"}
    for e in entries:
        orig_esc = e.original.replace("|", "\\|").replace("\n", " ")
        trans_esc = e.translated.replace("|", "\\|").replace("\n", " ")
        out.append(f"| {e.time_str} | {badge.get(e.source, e.source)} | {orig_esc} | {trans_esc} |")
    out.append("")
    return "\n".join(out)


def render_html(
    entries: list[TranscriptEntry],
    bookmarks: list[BookmarkEntry],
    vocab: list[VocabEntry],
    glossary: dict[str, str],
    title: Optional[str] = None,
    summary_text: str = "",
) -> str:
    """Render a self-contained dark-mode interactive HTML review report."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    heading = html.escape(title or f"视频实时翻译复盘报告 ({now_str})")

    summary_html = ""
    if summary_text.strip():
        summary_html = (
            "<section class='card'><h2>核心摘要</h2>"
            f"<pre class='summary'>{html.escape(summary_text.strip())}</pre></section>"
        )

    bm_rows = "".join(
        f"<li><span class='time'>[{html.escape(b.time_str)}]</span> "
        f"<strong>{html.escape(b.translated)}</strong>"
        f"{' <span class=note>' + html.escape(b.note) + '</span>' if b.note else ''}"
        f"{'<div class=orig>' + html.escape(b.original) + '</div>' if b.original else ''}</li>"
        for b in bookmarks
    )
    bm_section = f"<section class='card'><h2>高光收藏 ({len(bookmarks)})</h2><ul>{bm_rows}</ul></section>" if bookmarks else ""

    vocab_cards = "".join(
        f"<div class='vitem'><b>{html.escape(v.word)}</b> "
        f"<span class='ph'>{html.escape(v.phonetic)}</span> — {html.escape(v.meaning)}"
        f"{'<div class=orig>' + html.escape(v.context_sentence) + '</div>' if v.context_sentence else ''}</div>"
        for v in vocab
    )
    vocab_section = f"<section class='card'><h2>生词本 ({len(vocab)})</h2>{vocab_cards}</section>" if vocab else ""

    badge = {"audio": "语音", "ocr": "画面", "mcp": "反重力"}
    entry_rows = "".join(
        f"<tr class='row-item'>"
        f"<td class='time'>{html.escape(e.time_str)}</td>"
        f"<td><span class='tag tag-{html.escape(e.source)}'>{html.escape(badge.get(e.source, e.source))}</span></td>"
        f"<td class='orig'>{html.escape(e.original)}</td>"
        f"<td class='trans'>{html.escape(e.translated)}</td>"
        f"</tr>"
        for e in entries
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{heading}</title>
<style>
  body {{ margin:0; padding:24px; background:#0b1020; color:#e2e8f0; font-family:"Microsoft YaHei UI","Segoe UI",sans-serif; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  h1 {{ font-size:22px; margin:0 0 6px; color:#f8fafc; }}
  .meta {{ color:#94a3b8; font-size:13px; margin-bottom:18px; }}
  .card {{ background:#131b2e; border:1px solid #24314f; border-radius:12px; padding:16px 18px; margin-bottom:16px; }}
  h2 {{ font-size:16px; margin:0 0 12px; color:#7dd3fc; }}
  input.search {{ width:100%; box-sizing:border-box; padding:10px 12px; border-radius:8px; border:1px solid #334155; background:#0f172a; color:#fff; margin-bottom:12px; font-size:14px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #1e293b; vertical-align:top; }}
  th {{ color:#94a3b8; font-weight:600; }}
  .time {{ color:#94a3b8; white-space:nowrap; font-family:monospace; }}
  .orig {{ color:#94a3b8; font-size:13px; }}
  .trans {{ color:#f8fafc; font-weight:500; }}
  .tag {{ display:inline-block; padding:2px 7px; border-radius:99px; font-size:11px; font-weight:600; }}
  .tag-audio {{ background:#0c4a6e; color:#7dd3fc; }}
  .tag-ocr {{ background:#064e3b; color:#6ee7b7; }}
  .tag-mcp {{ background:#4c1d95; color:#ddd6fe; }}
  .note {{ color:#fde047; font-size:12px; }}
  .ph {{ color:#93c5fd; font-size:12px; }}
  .vitem {{ padding:8px 0; border-bottom:1px solid #1e293b; }}
  pre.summary {{ white-space:pre-wrap; font-family:inherit; margin:0; line-height:1.6; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{heading}</h1>
  <div class="meta">导出时间: {html.escape(now_str)} · 字幕 {len(entries)} 条 · 高光 {len(bookmarks)} 条 · 生词 {len(vocab)} 个 · 术语 {len(glossary)} 条</div>
  {summary_html}
  {bm_section}
  {vocab_section}
  <section class="card">
    <h2>完整双语时间线</h2>
    <input class="search" type="search" placeholder="输入关键词实时筛选原文或译文..." oninput="filterRows(this.value)" />
    <table>
      <thead><tr><th>时间</th><th>来源</th><th>原文</th><th>译文</th></tr></thead>
      <tbody id="tbody">{entry_rows}</tbody>
    </table>
  </section>
</div>
<script>
function filterRows(q) {{
  q = (q || '').toLowerCase();
  document.querySelectorAll('#tbody tr').forEach(tr => {{
    tr.style.display = tr.textContent.toLowerCase().includes(q) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""


def export_session(
    state: AppState,
    fmt: str = "markdown",
    output_path: Optional[Path] = None,
    include_vocab: bool = True,
    summary_text: str = "",
) -> Path:
    """Export the active session to disk in markdown, srt, html, or anki format."""
    norm = (fmt or "markdown").strip().lower()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exports_dir = state.data_dir / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    if norm in ("anki", "tsv"):
        target = output_path or (exports_dir / f"anki_vocab_{ts}.tsv")
        return state.vocab.export_anki_tsv(target)

    entries = state.get_all_entries()
    bookmarks = state.list_bookmarks(limit=500)
    vocab = state.vocab.list_entries(limit=500) if include_vocab else []
    glossary = state.get_glossary()

    if norm == "srt":
        target = output_path or (exports_dir / f"subtitles_{ts}.srt")
        content = render_srt(entries, bilingual=True)
    elif norm in ("md", "markdown"):
        target = output_path or (exports_dir / f"notes_{ts}.md")
        content = render_markdown(entries, bookmarks, vocab, glossary, summary_text=summary_text)
    elif norm == "html":
        target = output_path or (exports_dir / f"report_{ts}.html")
        content = render_html(entries, bookmarks, vocab, glossary, summary_text=summary_text)
    else:
        raise ValueError(f"不支持的导出格式 '{fmt}'，可选: markdown, srt, html, anki")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target
