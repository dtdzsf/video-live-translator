"""Unit tests for presets, post-processing, vocab/Anki, bookmarks, exporter, summarizer, and TTS."""

from __future__ import annotations

import json
import time
from pathlib import Path

from PIL import Image

from video_translator.config import AppConfig
from video_translator.exporter import export_session, render_html, render_markdown, render_srt
from video_translator.postprocess import (
    clean_subtitle_text,
    extract_candidate_words,
    is_already_target_language,
)
from video_translator.presets import get_preset, list_presets
from video_translator.screen_ocr import ScreenOCRWorker
from video_translator.state import AppState, Region
from video_translator.summarizer import summarize_session
from video_translator.translator import TranslationEngine
from video_translator.tts_speaker import WindowsTTSSpeaker


def test_scene_presets_and_config_application(tmp_path: Path) -> None:
    presets = list_presets()
    keys = {p["key"] for p in presets}
    assert {"general", "tech", "anime", "podcast"} == keys

    cfg = AppConfig()
    state = AppState(cfg, data_dir=tmp_path)
    state.set_ocr_region(Region(0, 0, 500, 100), auto_enable=False)

    snap = state.apply_scene_preset("anime")
    assert snap["scene_preset"] == "anime"
    assert snap["overlay_theme"] == "cinema_gold"
    assert cfg.ocr_interval_seconds == 0.40
    assert cfg.vad_silence_seconds == 0.45

    snap_pod = state.apply_scene_preset("podcast")
    assert snap_pod["ocr_enabled"] is False
    assert get_preset("tech").key == "tech"


def test_postprocess_cleaning_and_target_lang_skip(tmp_path: Path) -> None:
    noisy = "01:23 / 12:34  1080p60  Hello Antigravity HD  MyWatermark"
    cleaned = clean_subtitle_text(noisy, ignore_patterns=["MyWatermark"])
    assert cleaned == "Hello Antigravity"

    assert is_already_target_language("这是一段纯中文测试字幕", "zh-CN") is True
    assert is_already_target_language("This is an English subtitle", "zh-CN") is False
    assert is_already_target_language("これは日本語の字幕です", "zh-CN") is False

    words = extract_candidate_words("Use Agentic-Loop and MCP tools, MCP!")
    assert words == ["Use", "Agentic-Loop", "and", "MCP", "tools"]

    # Verify TranslationEngine skips network call when text is already Chinese.
    cfg = AppConfig(translator_provider="free", target_lang="zh-CN", skip_target_language=True)
    state = AppState(cfg, data_dir=tmp_path)
    engine = TranslationEngine(cfg, state)
    called = False

    def fail_if_called(*_a, **_kw):
        nonlocal called
        called = True
        return []

    engine._http_get_json = fail_if_called  # type: ignore[method-assign]
    assert engine.translate("这段已经是中文了，不需要调用接口") == "这段已经是中文了，不需要调用接口"
    assert called is False


def test_vocab_store_lookup_and_anki_export(tmp_path: Path, monkeypatch) -> None:
    cfg = AppConfig(translator_provider="free", target_lang="zh-CN")
    state = AppState(cfg, data_dir=tmp_path)
    engine = TranslationEngine(cfg, state)
    engine._http_get_json = lambda url, headers=None: [[["幂等的", "idempotent"]]]  # type: ignore[method-assign]

    monkeypatch.setattr(
        "video_translator.translator.lookup_english_dictionary",
        lambda w: {
            "word": w,
            "phonetic": "/ˌaɪ.dɛmˈpoʊ.tənt/",
            "part_of_speech": "adjective",
            "definitions": ["(adjective) Denoting an element unchanged when multiplied by itself."],
        },
    )

    info = engine.lookup_word(
        "idempotent",
        context_sentence="Make sure the retry API is idempotent.",
        context_translation="确保重试接口是幂等的。",
        save_to_vocab=True,
    )
    assert info["meaning"] == "幂等的"
    assert info["phonetic"] == "/ˌaɪ.dɛmˈpoʊ.tənt/"
    assert state.vocab.count() == 1

    # Reload persistence check + Anki TSV format check.
    reloaded = AppState(cfg, data_dir=tmp_path)
    assert reloaded.vocab.count() == 1
    tsv_path = export_session(reloaded, fmt="anki")
    tsv_text = tsv_path.read_text(encoding="utf-8")
    assert "idempotent /ˌaɪ.dɛmˈpoʊ.tənt/" in tsv_text
    assert "Make sure the retry API is idempotent." in tsv_text


def test_session_jsonl_bookmarks_search_and_exports(tmp_path: Path) -> None:
    cfg = AppConfig(save_session_jsonl=True)
    state = AppState(cfg, data_dir=tmp_path)

    e1 = state.add_entry("audio", "Welcome to the architecture talk.", "欢迎来到架构分享。")
    e2 = state.add_entry("ocr", "Zero-copy streaming pipeline", "零拷贝流式管线")
    e3 = state.add_entry("mcp", "Key takeaway", "核心结论：先快路径后精翻")

    # Verify JSONL file persisted all 3 lines.
    lines = state.session_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[1])["original"] == "Zero-copy streaming pipeline"

    # Full-text search
    hits = state.search_entries("零拷贝")
    assert [h.id for h in hits] == [e2.id]

    # Bookmark with surrounding context
    bm = state.add_bookmark(note="架构重点", entry_id=e2.id)
    assert bm.entry_id == e2.id
    assert len(bm.context) >= 2

    state.set_glossary_term("Zero-copy", "零拷贝")
    state.vocab.upsert("pipeline", "管线", context_sentence=e2.original)

    # Export SRT, Markdown, and HTML
    srt_path = export_session(state, fmt="srt")
    md_path = export_session(state, fmt="markdown")
    html_path = export_session(state, fmt="html")

    srt_content = srt_path.read_text(encoding="utf-8")
    assert "00:00:00,000 --> " in srt_content
    assert "零拷贝流式管线" in srt_content

    md_content = md_path.read_text(encoding="utf-8")
    assert "## 高光收藏时刻" in md_content
    assert "## 生词本" in md_content
    assert "架构重点" in md_content

    html_content = html_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_content
    assert "零拷贝流式管线" in html_content
    assert e1.translated in html_content and e3.translated in html_content


def test_summarizer_extractive_and_llm(tmp_path: Path) -> None:
    cfg = AppConfig(translator_provider="free")
    state = AppState(cfg, data_dir=tmp_path)
    engine = TranslationEngine(cfg, state)

    state.add_entry("audio", "Streaming transformers reduce latency significantly.", "流式 Transformer 显著降低延迟。")
    state.add_entry("audio", "Quantization allows local Whisper models to run fast.", "量化让本地 Whisper 模型运行飞快。")
    state.add_bookmark("重点")

    res_ext = summarize_session(cfg, state, engine, minutes=10)
    assert res_ext["mode"] == "extractive"
    assert res_ext["entry_count"] == 2
    assert "Whisper" in res_ext["summary"] or "高频关键词" in res_ext["summary"]

    # Mock LLM summary path
    cfg.translator_provider = "openai_compat"
    cfg.openai_base_url = "http://127.0.0.1:11434/v1"
    engine._http_post_json = lambda url, payload, headers=None: {  # type: ignore[method-assign]
        "choices": [{"message": {"content": "1. 主题：低延迟本地推理\n2. 要点：量化与流式处理"}}]
    }
    res_llm = summarize_session(cfg, state, engine, minutes=10)
    assert res_llm["mode"] == "openai_compat"
    assert "低延迟本地推理" in res_llm["summary"]


def test_tts_speaker_latest_only_and_snapshot_translate(tmp_path: Path) -> None:
    cfg = AppConfig(tts_enabled=True, translator_provider="free")
    state = AppState(cfg, data_dir=tmp_path)
    spoken: list[str] = []

    speaker = WindowsTTSSpeaker(cfg, state, speak_fn=spoken.append)
    speaker.start()
    try:
        state.add_entry("audio", "Hello", "你好，测试朗读")
        deadline = time.time() + 2.0
        while not spoken and time.time() < deadline:
            time.sleep(0.05)
    finally:
        speaker.stop()
    assert spoken == ["你好，测试朗读"]

    # Test one-shot snapshot OCR + translate (Ctrl+Alt+Q flow)
    engine = TranslationEngine(cfg, state)
    engine._http_get_json = lambda url, headers=None: [[["架构总览", "Architecture Overview"]]]  # type: ignore[method-assign]

    class StubCap:
        def capture_to_file(self, save_path: Path, region=None, full_screen=False):
            save_path.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (240, 80), color=(10, 10, 10))
            img.save(save_path, format="PNG")
            return save_path, img

    class StubOCR:
        def extract_text(self, img):
            return "12:34 / 45:00 Architecture Overview 1080p60"

    worker = ScreenOCRWorker(
        cfg,
        state,
        engine,
        capturer=StubCap(),  # type: ignore[arg-type]
        ocr_engine=StubOCR(),  # type: ignore[arg-type]
    )
    snap = worker.capture_snapshot_and_translate(Region(10, 20, 240, 80), pin_seconds=5.0)
    assert snap["ocr_text"] == "Architecture Overview"
    assert snap["translated"] == "架构总览"
    assert state.is_overlay_pinned() is True


def test_batch_subtitle_file_translation(tmp_path: Path) -> None:
    from video_translator.subtitle_file import parse_subtitle_content, translate_subtitle_file

    vtt_text = """WEBVTT

00:01.000 --> 00:04.200
<i>Welcome to the lecture</i>

00:05.000 --> 00:08.500
Let's inspect the MCP pipeline.
"""
    cues = parse_subtitle_content(vtt_text)
    assert len(cues) == 2
    assert cues[0].start == "00:00:01,000"
    assert cues[0].text == "Welcome to the lecture"

    vtt_path = tmp_path / "demo.vtt"
    vtt_path.write_text(vtt_text, encoding="utf-8")

    cfg = AppConfig(translator_provider="free")
    state = AppState(cfg, data_dir=tmp_path)
    engine = TranslationEngine(cfg, state)
    mapping = {
        "Welcome to the lecture": "欢迎来到本讲座",
        "Let's inspect the MCP pipeline.": "让我们查看 MCP 管线。",
    }
    engine.translate = lambda text, source_lang=None: mapping.get(text, text)  # type: ignore[method-assign]

    res = translate_subtitle_file(vtt_path, engine)
    assert res["ok"] is True
    assert res["cue_count"] == 2
    out_text = Path(res["output_path"]).read_text(encoding="utf-8")
    assert "欢迎来到本讲座\nWelcome to the lecture" in out_text
    assert "00:00:05,000 --> 00:00:08,500" in out_text

