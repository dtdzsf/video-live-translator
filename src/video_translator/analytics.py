"""Session learning analytics, speaking pace metrics, and smart vocabulary recommendations."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .postprocess import extract_candidate_words
from .state import AppState

_COMMON_STOPWORDS = {
    "about", "after", "again", "against", "almost", "already", "always", "another",
    "around", "because", "before", "being", "between", "could", "different", "does",
    "doing", "during", "every", "first", "found", "going", "great", "having", "however",
    "into", "just", "know", "later", "like", "little", "looking", "making", "maybe",
    "might", "more", "most", "much", "need", "never", "nothing", "often", "other",
    "people", "place", "please", "point", "pretty", "quite", "really", "right",
    "should", "since", "something", "sometimes", "start", "still", "taking", "thank",
    "thanks", "their", "there", "these", "thing", "things", "think", "those", "though",
    "through", "today", "together", "under", "using", "usually", "video", "want",
    "watch", "watching", "where", "which", "while", "without", "would", "years", "your",
}


def compute_learning_insights(state: AppState, max_suggestions: int = 12) -> dict[str, Any]:
    """Compute watching metrics, source distribution, and suggested new vocabulary words."""
    entries = state.get_all_entries()
    source_counts: Counter[str] = Counter(e.source for e in entries)

    duration_minutes = 0.0
    subtitles_per_min = 0.0
    if len(entries) >= 2:
        duration_minutes = max(0.05, (entries[-1].timestamp - entries[0].timestamp) / 60.0)
        subtitles_per_min = round(len(entries) / duration_minutes, 1)

    existing_vocab = {v.word.lower() for v in state.vocab.list_entries(limit=5000)}
    word_counts: Counter[str] = Counter()
    word_examples: dict[str, tuple[str, str]] = {}

    for e in entries:
        for word in extract_candidate_words(e.original, min_len=5):
            low = word.lower()
            if low in _COMMON_STOPWORDS or low in existing_vocab:
                continue
            word_counts[low] += 1
            if low not in word_examples:
                word_examples[low] = (e.original, e.translated)

    # Prefer words that appeared multiple times or longer domain words.
    ranked = sorted(
        word_counts.items(),
        key=lambda kv: (kv[1], len(kv[0])),
        reverse=True,
    )[: max(1, int(max_suggestions))]

    suggested_words = [
        {
            "word": word,
            "occurrences": count,
            "example_original": word_examples[word][0],
            "example_translated": word_examples[word][1],
        }
        for word, count in ranked
    ]

    return {
        "total_subtitles": len(entries),
        "source_breakdown": dict(source_counts),
        "duration_minutes": round(duration_minutes, 1),
        "subtitles_per_minute": subtitles_per_min,
        "vocab_count": state.vocab.count(),
        "bookmark_count": len(state.list_bookmarks(500)),
        "glossary_count": len(state.get_glossary()),
        "suggested_new_words": suggested_words,
    }
