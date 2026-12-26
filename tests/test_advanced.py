"""Tests for session archive, cross-video search, glossary packs, analytics, clipboard watch, and Win auto-setup."""

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path

import httpx
import pytest

from video_translator.analytics import compute_learning_insights
from video_translator.clipboard_watch import ClipboardTranslator, should_translate_clipboard_text
from video_translator.config import AppConfig
from video_translator.glossary_packs import list_glossary_packs
from video_translator.mcp_server import BackgroundMCPServer
from video_translator.session_archive import SessionArchive
from video_translator.state import AppState
from video_translator.translator import TranslationEngine
from video_translator.win_utils import (
    format_doctor_report,
    install_antigravity_mcp_and_skill,
    run_environment_doctor,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_glossary_packs_and_learning_insights(tmp_path: Path) -> None:
    packs = list_glossary_packs()
    assert {p["key"] for p in packs} == {"ai_llm", "software_dev", "finance_econ", "gaming_acg"}

    cfg = AppConfig()
    state = AppState(cfg, data_dir=tmp_path)
    state.set_glossary_term("CustomTerm", "自定义术语")

    info = state.merge_glossary_pack("ai_llm")
    assert info["added"] >= 15
    assert state.get_glossary()["CustomTerm"] == "自定义术语"
    assert "KV Cache" in state.get_glossary()

    state.add_entry("audio", "Quantization improves transformer throughput and latency.", "量化提升了模型吞吐量与延迟。")
    state.add_entry("ocr", "Quantization with KV Cache reduces memory bandwidth.", "量化结合 KV 缓存减少显存带宽。")
    state.vocab.upsert("latency", "延迟")

    insights = compute_learning_insights(state)
    assert insights["total_subtitles"] == 2
    assert insights["source_breakdown"] == {"audio": 1, "ocr": 1}
    suggested_names = [w["word"] for w in insights["suggested_new_words"]]
    assert "quantization" in suggested_names
    assert "latency" not in suggested_names  # already in vocab book


def test_clipboard_watch_filtering_and_translation(tmp_path: Path) -> None:
    assert should_translate_clipboard_text("https://example.com/video") is False
    assert should_translate_clipboard_text("C:\\Users\\demo\\file.mp4") is False
    assert should_translate_clipboard_text('{"a": 1}') is False
    assert should_translate_clipboard_text("12345") is False
    assert should_translate_clipboard_text("Eventual consistency in distributed systems") is True

    cfg = AppConfig(clipboard_enabled=True, translator_provider="free")
    state = AppState(cfg, data_dir=tmp_path)
    engine = TranslationEngine(cfg, state)
    engine.translate = lambda text, source_lang=None: f"译:{text}"  # type: ignore[method-assign]

    watcher = ClipboardTranslator(state, engine)
    watcher.seed_current("Initial stale clipboard")

    # Stale initial text is ignored.
    assert watcher.handle_text("Initial stale clipboard") is None
    # URL is ignored.
    assert watcher.handle_text("https://antigravity.google") is None
    # Valid copied sentence translates and pins on overlay.
    entry = watcher.handle_text("Backpressure prevents memory overflow")
    assert entry is not None
    assert entry.source == "clip"
    assert entry.translated == "译:Backpressure prevents memory overflow"
    # Duplicate copy does not re-trigger.
    assert watcher.handle_text("Backpressure prevents memory overflow") is None


def test_session_archive_cross_video_search_and_export(tmp_path: Path) -> None:
    cfg = AppConfig(save_session_jsonl=True)
    s1 = AppState(cfg, data_dir=tmp_path)
    s1.session_file = tmp_path / "sessions" / "session_20261220_100000.jsonl"
    s1.add_entry("audio", "Attention heads attend to different subspaces.", "注意力头关注不同子空间。")

    s2 = AppState(cfg, data_dir=tmp_path)
    s2.session_file = tmp_path / "sessions" / "session_20261221_150000.jsonl"
    s2.add_entry("ocr", "Zero-copy IPC ring buffer", "零拷贝进程间环形缓冲区")

    archive = SessionArchive(tmp_path)
    sessions = archive.list_sessions()
    assert len(sessions) == 2

    hits = archive.search_all_sessions("子空间")
    assert len(hits) == 1
    assert hits[0]["session"] == "session_20261220_100000.jsonl"

    loaded = archive.load_session("session_20261221_150000.jsonl")
    assert len(loaded) == 1
    assert loaded[0].translated == "零拷贝进程间环形缓冲区"

    exp_path = archive.export_historical_session("session_20261221_150000.jsonl", fmt="srt")
    assert exp_path.exists()
    assert "零拷贝进程间环形缓冲区" in exp_path.read_text(encoding="utf-8")


def test_antigravity_auto_installer_and_doctor(tmp_path: Path) -> None:
    fake_home = tmp_path / "home"
    cfg_dir = fake_home / ".gemini" / "config"
    cfg_dir.mkdir(parents=True)
    # Seed an existing unrelated MCP server to verify non-destructive merge.
    (cfg_dir / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"other-server": {"command": "echo"}}}),
        encoding="utf-8",
    )

    cfg = AppConfig(mcp_port=8765)
    res = install_antigravity_mcp_and_skill(cfg, home_dir=fake_home)
    assert res["ok"] is True
    assert Path(res["backup_path"]).exists()
    assert res["skill_installed_path"] is not None
    assert Path(res["skill_installed_path"]).exists()

    merged = json.loads((cfg_dir / "mcp_config.json").read_text(encoding="utf-8"))
    assert "other-server" in merged["mcpServers"]
    assert merged["mcpServers"]["video-translator"]["serverUrl"] == "http://127.0.0.1:8765/mcp"

    report = run_environment_doctor(cfg, home_dir=fake_home)
    assert report["antigravity_mcp_registered"] is True
    assert report["antigravity_skill_installed"] is True
    text = format_doctor_report(report)
    assert "Antigravity MCP 已注册: 是" in text


def test_new_mcp_tools_and_dashboard_flashcard_endpoints(tmp_path: Path) -> None:
    mcp_client_mod = pytest.importorskip("mcp.client.streamable_http")
    from mcp import ClientSession

    port = _find_free_port()
    cfg = AppConfig(mcp_host="127.0.0.1", mcp_port=port, translator_provider="free")
    state = AppState(cfg, data_dir=tmp_path)
    state.add_entry("audio", "Distillation compresses large neural networks.", "蒸馏压缩大型神经网络。")
    state.vocab.upsert("distillation", "蒸馏", phonetic="/ˌdɪstɪˈleɪʃən/", context_sentence="Distillation compresses models.")
    translator = TranslationEngine(cfg, state)

    server = BackgroundMCPServer(config=cfg, state=state, translator=translator)
    assert server.start(wait_timeout=5.0) is True
    base_url = f"http://127.0.0.1:{port}"

    async def _run() -> None:
        streamable_client = getattr(mcp_client_mod, "streamable_http_client", None) or getattr(
            mcp_client_mod, "streamablehttp_client"
        )
        async with streamable_client(server.endpoint_url) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()

                # Verify 26 MCP tools & 6 resources including new additions
                tools = {t.name for t in (await session.list_tools()).tools}
                assert {
                    "load_glossary_pack",
                    "list_past_sessions",
                    "search_all_sessions",
                    "load_past_session",
                    "get_learning_insights",
                }.issubset(tools)
                assert len(tools) >= 26

                res_uris = {str(r.uri) for r in (await session.list_resources()).resources}
                assert "video://insights" in res_uris

                r_pack = await session.call_tool("load_glossary_pack", {"pack": "software_dev"})
                assert json.loads(r_pack.content[0].text)["ok"] is True

                r_sess = await session.call_tool("list_past_sessions", {})
                assert json.loads(r_sess.content[0].text)["count"] >= 1

                r_global = await session.call_tool("search_all_sessions", {"query": "神经网络"})
                assert json.loads(r_global.content[0].text)["count"] == 1

                r_ins = await session.call_tool("get_learning_insights", {})
                assert json.loads(r_ins.content[0].text)["total_subtitles"] == 1

        async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
            r_rev = await client.post("/api/vocab/review", json={"word": "distillation", "mastered": True})
            assert r_rev.status_code == 200
            assert r_rev.json()["vocab"]["mastered"] is True

            r_pack_http = await client.post("/api/glossary/packs", json={"pack": "gaming_acg"})
            assert r_pack_http.status_code == 200
            assert r_pack_http.json()["ok"] is True

            r_ins_http = await client.get("/api/insights")
            assert r_ins_http.status_code == 200
            assert r_ins_http.json()["total_subtitles"] == 1

            r_search_http = await client.get("/api/sessions/search", params={"q": "神经网络"})
            assert r_search_http.status_code == 200
            assert r_search_http.json()["count"] == 1

    try:
        asyncio.run(_run())
    finally:
        server.stop()
