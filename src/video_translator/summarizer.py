"""Session summarizer with LLM support and zero-config extractive fallback."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .config import AppConfig
from .postprocess import extract_candidate_words
from .state import AppState, TranscriptEntry
from .translator import TranslationEngine, TranslationError


def summarize_session(
    config: AppConfig,
    state: AppState,
    translator: TranslationEngine,
    minutes: float = 10.0,
) -> dict[str, Any]:
    """Summarize recent video transcript using configured LLM or local extractive fallback."""
    entries = state.get_entries_since(minutes=minutes)
    if not entries:
        entries = state.get_recent_entries(count=40)

    if not entries:
        return {
            "mode": "empty",
            "entry_count": 0,
            "summary": "当前暂无可总结的字幕记录，请先播放视频。",
            "top_terms": [],
        }

    top_terms = _extract_frequent_terms(entries, limit=8)
    provider = (config.translator_provider or "free").strip().lower()

    if provider in ("gemini", "openai_compat"):
        try:
            llm_summary = _summarize_with_llm(config, translator, entries)
            if llm_summary:
                return {
                    "mode": provider,
                    "entry_count": len(entries),
                    "summary": llm_summary,
                    "top_terms": top_terms,
                }
        except TranslationError:
            pass

    return {
        "mode": "extractive",
        "entry_count": len(entries),
        "summary": _extractive_summary(entries, state, top_terms),
        "top_terms": top_terms,
    }


def _summarize_with_llm(
    config: AppConfig,
    translator: TranslationEngine,
    entries: list[TranscriptEntry],
) -> str:
    transcript_lines = "\n".join(
        f"[{e.time_str}] {e.original} | {e.translated}" for e in entries[-60:]
    )
    prompt = (
        f"请用 {config.target_lang} 对以下视频实时字幕做精炼总结，输出格式：\n"
        "1. 一句话主题\n"
        "2. 3~5 条核心要点\n"
        "3. 关键术语或表达（如有）\n\n"
        f"{transcript_lines}"
    )

    provider = config.translator_provider.strip().lower()
    if provider == "gemini":
        api_key = config.resolved_gemini_api_key()
        if not api_key:
            raise TranslationError("missing gemini key")
        model = config.gemini_model.strip() or "gemini-2.5-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.25, "maxOutputTokens": 600},
        }
        data = translator._http_post_json(url, payload)
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()

    base_url = (config.openai_base_url or "https://api.openai.com/v1").rstrip("/")
    api_key = config.resolved_openai_api_key()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {
        "model": config.openai_model.strip() or "gpt-4o-mini",
        "temperature": 0.25,
        "max_tokens": 600,
        "messages": [
            {"role": "system", "content": "You summarize video transcripts clearly and concisely."},
            {"role": "user", "content": prompt},
        ],
    }
    data = translator._http_post_json(f"{base_url}/chat/completions", payload, headers=headers)
    return str(data["choices"][0]["message"]["content"]).strip()


def _extract_frequent_terms(entries: list[TranscriptEntry], limit: int = 8) -> list[str]:
    stopwords = {
        "the", "and", "that", "this", "with", "from", "have", "your", "about",
        "they", "them", "there", "their", "what", "when", "where", "which",
        "will", "would", "could", "should", "into", "just", "like", "know",
        "then", "than", "also", "more", "some", "very", "here", "make", "really",
        "going", "because", "actually", "think", "right", "well", "okay", "yeah",
    }
    counter: Counter[str] = Counter()
    for e in entries:
        for word in extract_candidate_words(e.original, min_len=4):
            low = word.lower()
            if low not in stopwords:
                counter[word] += 1
    return [w for w, _cnt in counter.most_common(limit)]


def _extractive_summary(
    entries: list[TranscriptEntry],
    state: AppState,
    top_terms: list[str],
) -> str:
    lines: list[str] = [
        f"共收录 {len(entries)} 条字幕（时间段 {entries[0].time_str} ~ {entries[-1].time_str}）。"
    ]

    bookmarks = state.list_bookmarks(limit=5)
    if bookmarks:
        lines.append("\n【高光收藏】")
        for b in bookmarks:
            lines.append(f"- [{b.time_str}] {b.translated}")

    # Pick up to 5 longest informative distinct translated statements as highlights.
    candidates = sorted(
        {e.translated: e for e in entries if len(e.translated) >= 8}.values(),
        key=lambda e: len(e.translated),
        reverse=True,
    )[:5]
    candidates.sort(key=lambda e: e.timestamp)

    if candidates:
        lines.append("\n【关键句摘录】")
        for c in candidates:
            lines.append(f"- [{c.time_str}] {c.translated}")

    if top_terms:
        lines.append("\n【高频关键词】" + "、".join(top_terms))

    return "\n".join(lines)
