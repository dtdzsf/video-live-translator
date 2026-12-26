"""Fast-path real-time translation engine with glossary injection, context, and caching."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from typing import Any, Optional

from .config import AppConfig
from .postprocess import is_already_target_language
from .state import AppState
from .vocab import lookup_english_dictionary

try:
    import httpx
except ImportError:  # pragma: no cover - fallback to urllib when httpx isn't installed
    httpx = None  # type: ignore[assignment]


class TranslationError(RuntimeError):
    """Raised when a translation backend call fails."""


class TranslationEngine:
    """Multi-backend low-latency translator supporting Free, Gemini, and OpenAI-compatible APIs."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        timeout_seconds: float = 12.0,
        cache_size: int = 256,
    ) -> None:
        self.config = config
        self.state = state
        self.timeout_seconds = timeout_seconds
        self._cache_size = cache_size
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._cache_lock = threading.Lock()

    def translate(self, text: str, source_lang: Optional[str] = None) -> str:
        """Translate a subtitle segment using the configured backend and active glossary."""
        cleaned = _normalize_text(text)
        if not cleaned:
            return ""

        src = source_lang or self.config.source_lang or "auto"
        target = self.config.target_lang or "zh-CN"

        if self.config.skip_target_language and is_already_target_language(cleaned, target):
            return cleaned

        provider = (self.config.translator_provider or "free").strip().lower()
        glossary = self.state.get_glossary()

        cache_key = self._make_cache_key(provider, src, target, cleaned, glossary)
        cached = self._cache_get(cache_key)
        if cached is not None:
            return cached

        if provider == "gemini":
            result = self._translate_gemini(cleaned, target, glossary)
        elif provider == "openai_compat":
            result = self._translate_openai_compat(cleaned, target, glossary)
        else:
            result = self._translate_free(cleaned, src, target, glossary)

        result = _clean_model_output(result)
        if result:
            self._cache_set(cache_key, result)
        return result

    def lookup_word(
        self,
        word: str,
        context_sentence: str = "",
        context_translation: str = "",
        save_to_vocab: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        """Look up phonetics, English dictionary definition, and target-language meaning."""
        clean_word = _normalize_text(word)
        if not clean_word:
            raise ValueError("待查询单词不能为空")

        dict_info = lookup_english_dictionary(clean_word)
        meaning = ""
        try:
            meaning = self.translate(clean_word)
        except TranslationError:
            meaning = dict_info["definitions"][0] if dict_info["definitions"] else clean_word

        if save_to_vocab:
            self.state.vocab.upsert(
                clean_word,
                meaning,
                phonetic=dict_info.get("phonetic", ""),
                part_of_speech=dict_info.get("part_of_speech", ""),
                context_sentence=context_sentence,
                context_translation=context_translation,
                notes=notes,
            )

        return {
            "word": clean_word,
            "meaning": meaning,
            "phonetic": dict_info.get("phonetic", ""),
            "part_of_speech": dict_info.get("part_of_speech", ""),
            "definitions": dict_info.get("definitions", []),
            "saved_to_vocab": save_to_vocab,
        }

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

    # ------------------------------------------------------------------
    # Prompt building (shared by Gemini & OpenAI-compatible backends)
    # ------------------------------------------------------------------
    def _build_llm_prompt(
        self,
        text: str,
        target_lang: str,
        glossary: dict[str, str],
    ) -> tuple[str, str]:
        system_lines = [
            f"You are a real-time video subtitle translator translating into {target_lang}.",
            "Rules:",
            "- Output ONLY the natural, concise translated subtitle text.",
            "- Do NOT add explanations, notes, quotes, or prefixes.",
            "- Keep terminology consistent and preserve code identifiers / numbers accurately.",
            "- If the input is already in the target language, lightly polish punctuation and return it.",
        ]
        if glossary:
            terms_str = "; ".join(f"{k} => {v}" for k, v in list(glossary.items())[:40])
            system_lines.append(f"- Mandatory glossary: {terms_str}")

        context_pairs = self.state.get_recent_context_pairs(limit=3)
        user_parts: list[str] = []
        if context_pairs:
            ctx = "\n".join(f"  {orig} -> {trans}" for orig, trans in context_pairs)
            user_parts.append(f"Recent subtitle context (for coherence only, do NOT repeat):\n{ctx}")
        user_parts.append(f"Translate this subtitle now:\n{text}")
        return "\n".join(system_lines), "\n\n".join(user_parts)

    # ------------------------------------------------------------------
    # Backend 1: Google Gemini REST API
    # ------------------------------------------------------------------
    def _translate_gemini(
        self,
        text: str,
        target_lang: str,
        glossary: dict[str, str],
    ) -> str:
        api_key = self.config.resolved_gemini_api_key()
        if not api_key:
            raise TranslationError("未配置 Gemini API Key（可在设置中填写或设置 GEMINI_API_KEY）")

        model = self.config.gemini_model.strip() or "gemini-2.5-flash"
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model, safe='')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
        )
        system_prompt, user_prompt = self._build_llm_prompt(text, target_lang, glossary)
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.15,
                "maxOutputTokens": 256,
            },
        }
        data = self._http_post_json(url, payload)
        try:
            candidates = data.get("candidates") or []
            parts = candidates[0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise TranslationError(f"Gemini 返回格式异常: {data}") from exc

    # ------------------------------------------------------------------
    # Backend 2: OpenAI-Compatible API (OpenAI / DeepSeek / Ollama / etc.)
    # ------------------------------------------------------------------
    def _translate_openai_compat(
        self,
        text: str,
        target_lang: str,
        glossary: dict[str, str],
    ) -> str:
        base_url = (self.config.openai_base_url or "https://api.openai.com/v1").rstrip("/")
        api_key = self.config.resolved_openai_api_key()
        # Local servers like Ollama may not require an API key.
        is_local = any(host in base_url for host in ("127.0.0.1", "localhost", "0.0.0.0"))
        if not api_key and not is_local:
            raise TranslationError("未配置 OpenAI 兼容接口的 API Key")

        model = self.config.openai_model.strip() or "gpt-4o-mini"
        url = f"{base_url}/chat/completions"
        system_prompt, user_prompt = self._build_llm_prompt(text, target_lang, glossary)
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model,
            "temperature": 0.15,
            "max_tokens": 256,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._http_post_json(url, payload, headers=headers)
        try:
            return str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise TranslationError(f"OpenAI 兼容接口返回格式异常: {data}") from exc

    # ------------------------------------------------------------------
    # Backend 3: Zero-config free translation (Google public translate endpoint)
    # ------------------------------------------------------------------
    def _translate_free(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
        glossary: dict[str, str],
    ) -> str:
        masked_text, placeholders = _apply_glossary_placeholders(text, glossary)
        params = urllib.parse.urlencode(
            {
                "client": "gtx",
                "sl": source_lang or "auto",
                "tl": target_lang or "zh-CN",
                "dt": "t",
                "q": masked_text,
            }
        )
        url = f"https://translate.googleapis.com/translate_a/single?{params}"
        data = self._http_get_json(url)
        try:
            segments = data[0]
            translated = "".join(seg[0] for seg in segments if seg and seg[0])
        except (IndexError, TypeError) as exc:
            raise TranslationError(f"免费翻译接口返回格式异常: {data}") from exc
        return _restore_glossary_placeholders(translated, placeholders)

    # ------------------------------------------------------------------
    # HTTP helpers (httpx preferred, urllib fallback)
    # ------------------------------------------------------------------
    def _http_get_json(self, url: str, headers: Optional[dict[str, str]] = None) -> Any:
        req_headers = {"User-Agent": "VideoLiveTranslator/0.1"}
        if headers:
            req_headers.update(headers)
        try:
            if httpx is not None:
                resp = httpx.get(url, headers=req_headers, timeout=self.timeout_seconds)
                resp.raise_for_status()
                return resp.json()
            req = urllib.request.Request(url, headers=req_headers, method="GET")
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise TranslationError(f"网络请求失败: {exc}") from exc

    def _http_post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: Optional[dict[str, str]] = None,
    ) -> Any:
        req_headers = {
            "Content-Type": "application/json",
            "User-Agent": "VideoLiveTranslator/0.1",
        }
        if headers:
            req_headers.update(headers)
        try:
            if httpx is not None:
                resp = httpx.post(
                    url,
                    json=payload,
                    headers=req_headers,
                    timeout=self.timeout_seconds,
                )
                resp.raise_for_status()
                return resp.json()
            body = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise TranslationError(f"翻译接口调用失败: {exc}") from exc

    # ------------------------------------------------------------------
    # LRU Cache helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _make_cache_key(
        provider: str,
        src: str,
        target: str,
        text: str,
        glossary: dict[str, str],
    ) -> str:
        glossary_blob = json.dumps(sorted(glossary.items()), ensure_ascii=False)
        raw = f"{provider}|{src}|{target}|{text}|{glossary_blob}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Optional[str]:
        with self._cache_lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
            return val

    def _cache_set(self, key: str, value: str) -> None:
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _clean_model_output(text: str) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'", "“", "「"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _apply_glossary_placeholders(
    text: str,
    glossary: dict[str, str],
) -> tuple[str, dict[str, str]]:
    """Substitute glossary terms with stable tokens before sending to non-LLM translators."""
    if not glossary:
        return text, {}
    masked = text
    placeholders: dict[str, str] = {}
    # Match longest terms first to prevent partial overlap.
    sorted_terms = sorted(glossary.items(), key=lambda kv: len(kv[0]), reverse=True)
    for idx, (term, target_val) in enumerate(sorted_terms):
        if not term:
            continue
        token = f"ZXGLOSS{idx}XZ"
        # Use word boundaries when the term is ASCII word characters.
        if re.fullmatch(r"[A-Za-z0-9_\- ]+", term):
            pattern = re.compile(rf"(?i)\b{re.escape(term)}\b")
        else:
            pattern = re.compile(re.escape(term), re.IGNORECASE)
        if pattern.search(masked):
            masked = pattern.sub(token, masked)
            placeholders[token] = target_val
    return masked, placeholders


def _restore_glossary_placeholders(text: str, placeholders: dict[str, str]) -> str:
    restored = text
    for token, target_val in placeholders.items():
        restored = re.sub(re.escape(token), lambda _m, v=target_val: v, restored, flags=re.IGNORECASE)
    return restored
