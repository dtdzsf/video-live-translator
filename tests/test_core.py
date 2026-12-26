"""Unit tests for config, shared state, translation engine, audio VAD, and screen OCR."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

from video_translator.audio_asr import (
    VadSegmenter,
    compute_rms,
    is_hallucination,
    pcm16_to_mono_16k,
)
from video_translator.config import AppConfig, load_config, save_config
from video_translator.screen_ocr import (
    ScreenOCRWorker,
    compute_frame_diff,
    image_to_small_gray,
    is_meaningful_ocr_text,
    text_similarity,
)
from video_translator.state import AppState, Region
from video_translator.translator import (
    TranslationEngine,
    _apply_glossary_placeholders,
    _restore_glossary_placeholders,
)


def test_config_persistence_and_env_fallback(tmp_path: Path, monkeypatch) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(
        translator_provider="gemini",
        whisper_model="base",
        mcp_port=9123,
        ocr_region={"left": 10, "top": 20, "width": 300, "height": 80},
    )
    save_config(cfg, cfg_path)

    loaded = load_config(cfg_path)
    assert loaded.translator_provider == "gemini"
    assert loaded.whisper_model == "base"
    assert loaded.mcp_port == 9123
    assert loaded.ocr_region == {"left": 10, "top": 20, "width": 300, "height": 80}

    monkeypatch.setenv("GEMINI_API_KEY", "test-env-key")
    assert loaded.resolved_gemini_api_key() == "test-env-key"


def test_state_transcript_glossary_and_long_poll(tmp_path: Path) -> None:
    cfg = AppConfig()
    state = AppState(cfg, data_dir=tmp_path)

    state.set_glossary_term("MCP", "模型上下文协议")
    assert state.get_glossary() == {"MCP": "模型上下文协议"}

    # Verify glossary persisted to disk.
    reloaded = AppState(cfg, data_dir=tmp_path)
    assert reloaded.get_glossary() == {"MCP": "模型上下文协议"}
    assert reloaded.remove_glossary_term("MCP") is True
    assert reloaded.get_glossary() == {}

    e1 = state.add_entry("audio", "Hello world", "你好世界")
    e2 = state.add_entry("ocr", "Slide Title", "幻灯片标题")
    assert len(state.get_recent_entries(10)) == 2
    assert [e.id for e in state.get_recent_entries(10, source="ocr")] == [e2.id]

    # Verify wait_for_new_entry wakes up when another thread pushes a new subtitle.
    def _delayed_push() -> None:
        time.sleep(0.12)
        state.add_entry("mcp", "Important note", "重点解释", pin_seconds=2.0)

    t = threading.Thread(target=_delayed_push)
    t.start()
    received = state.wait_for_new_entry(after_id=e2.id, timeout=3.0)
    t.join()

    assert received is not None
    assert received.source == "mcp"
    assert received.translated == "重点解释"
    assert state.is_overlay_pinned() is True


def test_translator_free_glossary_and_cache(tmp_path: Path) -> None:
    cfg = AppConfig(translator_provider="free", target_lang="zh-CN")
    state = AppState(cfg, data_dir=tmp_path)
    state.set_glossary_term("Agentic Loop", "智能体循环")

    engine = TranslationEngine(cfg, state)
    calls: list[str] = []

    def fake_get(url: str, headers=None):
        calls.append(url)
        # Extract masked query and simulate translation returning placeholder intact.
        return [[["这是一个 ZXGLOSS0XZ 示例", "This is an ZXGLOSS0XZ example"]]]

    engine._http_get_json = fake_get  # type: ignore[method-assign]

    out1 = engine.translate("This is an Agentic Loop example")
    assert out1 == "这是一个 智能体循环 示例"
    assert len(calls) == 1

    # Second identical call hits LRU cache.
    out2 = engine.translate("This is an Agentic Loop example")
    assert out2 == out1
    assert len(calls) == 1

    # Updating glossary invalidates cache key.
    state.set_glossary_term("Agentic Loop", "代理循环")
    out3 = engine.translate("This is an Agentic Loop example")
    assert out3 == "这是一个 代理循环 示例"
    assert len(calls) == 2


def test_translator_gemini_and_openai_prompt_injection(tmp_path: Path) -> None:
    cfg = AppConfig(
        translator_provider="gemini",
        gemini_api_key="dummy-key",
        target_lang="zh-CN",
    )
    state = AppState(cfg, data_dir=tmp_path)
    state.set_glossary_term("RAG", "检索增强生成")
    state.add_entry("audio", "Let us begin.", "我们开始吧。")

    engine = TranslationEngine(cfg, state)
    captured_payloads: list[dict] = []

    def fake_post(url: str, payload: dict, headers=None):
        captured_payloads.append(payload)
        if "generativelanguage" in url:
            return {"candidates": [{"content": {"parts": [{"text": "今天讲检索增强生成。"}]}}]}
        return {"choices": [{"message": {"content": "今天讲检索增强生成。"}}]}

    engine._http_post_json = fake_post  # type: ignore[method-assign]

    res_gemini = engine.translate("Today we cover RAG.")
    assert res_gemini == "今天讲检索增强生成。"
    assert "RAG => 检索增强生成" in captured_payloads[0]["system_instruction"]["parts"][0]["text"]
    assert "Let us begin." in captured_payloads[0]["contents"][0]["parts"][0]["text"]

    cfg.translator_provider = "openai_compat"
    cfg.openai_base_url = "http://127.0.0.1:11434/v1"
    cfg.openai_api_key = ""
    res_openai = engine.translate("Today we cover RAG.")
    assert res_openai == "今天讲检索增强生成。"
    assert len(captured_payloads) == 2
    assert "RAG => 检索增强生成" in captured_payloads[1]["messages"][0]["content"]


def test_glossary_placeholder_helpers() -> None:
    masked, mapping = _apply_glossary_placeholders(
        "Use Antigravity MCP with MCP tools",
        {"MCP": "模型上下文协议", "Antigravity MCP": "反重力MCP"},
    )
    restored = _restore_glossary_placeholders(masked, mapping)
    assert "反重力MCP" in restored
    assert "模型上下文协议" in restored


def test_audio_resampling_and_vad_segmenter() -> None:
    # Synthesize 48 kHz stereo 100ms tone and resample to 16 kHz mono.
    sr = 48000
    t = np.linspace(0, 0.1, int(sr * 0.1), endpoint=False)
    tone = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    stereo = np.column_stack([tone, tone]).reshape(-1)

    mono_16k = pcm16_to_mono_16k(stereo.tobytes(), sample_rate=sr, channels=2)
    assert mono_16k.dtype == np.float32
    assert abs(mono_16k.size - 1600) <= 2
    assert compute_rms(mono_16k) > 0.2

    # Feed silence -> voice (0.5s) -> silence (0.8s) into VadSegmenter.
    vad = VadSegmenter(
        sample_rate=16000,
        rms_threshold=0.05,
        silence_seconds=0.5,
        max_chunk_seconds=4.0,
        min_speech_seconds=0.3,
        pre_roll_seconds=0.1,
    )
    silence_frame = np.zeros(1600, dtype=np.float32)  # 0.1s
    voice_frame = np.full(1600, 0.25, dtype=np.float32)  # 0.1s

    emitted: list[np.ndarray] = []
    for _ in range(3):
        emitted.extend(vad.feed(silence_frame))
    assert not emitted

    for _ in range(5):
        emitted.extend(vad.feed(voice_frame))
    assert not emitted

    for _ in range(6):
        emitted.extend(vad.feed(silence_frame))
    assert len(emitted) == 1
    assert emitted[0].size >= int(16000 * 0.5)

    assert is_hallucination("Thank you for watching.") is True
    assert is_hallucination("...") is True
    assert is_hallucination("How does WASAPI loopback work?") is False


def test_screen_ocr_helpers_and_on_demand_capture(tmp_path: Path) -> None:
    img1 = Image.new("RGB", (320, 80), color=(0, 0, 0))
    img2 = Image.new("RGB", (320, 80), color=(255, 255, 255))

    g1 = image_to_small_gray(img1)
    g2 = image_to_small_gray(img2)
    assert compute_frame_diff(g1, g1) == 0.0
    assert compute_frame_diff(g1, g2) == 255.0
    assert text_similarity("Hello world", "hello world!") > 0.9
    assert is_meaningful_ocr_text("!") is False
    assert is_meaningful_ocr_text("System Architecture") is True

    class StubCapturer:
        def capture_to_file(self, save_path: Path, region=None, full_screen=False):
            save_path.parent.mkdir(parents=True, exist_ok=True)
            img1.save(save_path, format="PNG")
            return save_path, img1

    class StubOCR:
        def extract_text(self, img):
            return "Live Subtitle Demo"

    cfg = AppConfig()
    state = AppState(cfg, data_dir=tmp_path)
    state.set_ocr_region(Region(0, 0, 320, 80))
    translator = TranslationEngine(cfg, state)
    worker = ScreenOCRWorker(
        cfg,
        state,
        translator,
        capturer=StubCapturer(),  # type: ignore[arg-type]
        ocr_engine=StubOCR(),  # type: ignore[arg-type]
    )

    result = worker.capture_and_ocr_once()
    assert Path(result["image_path"]).exists()
    assert result["ocr_text"] == "Live Subtitle Demo"
    assert state.get_latest_screenshot() == result["image_path"]
