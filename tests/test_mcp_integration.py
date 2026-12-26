"""End-to-end integration tests for Streamable HTTP MCP (Tools/Resources/Prompts) + Live Web Dashboard."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
from PIL import Image

from video_translator.config import AppConfig
from video_translator.mcp_server import BackgroundMCPServer
from video_translator.screen_ocr import ScreenOCRWorker
from video_translator.state import AppState, Region
from video_translator.translator import TranslationEngine


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mcp_and_web_dashboard_end_to_end(tmp_path: Path, monkeypatch) -> None:
    mcp_client_mod = pytest.importorskip("mcp.client.streamable_http")
    from mcp import ClientSession

    monkeypatch.setattr(
        "video_translator.translator.lookup_english_dictionary",
        lambda w: {"word": w, "phonetic": "/tɛst/", "part_of_speech": "noun", "definitions": ["(noun) a trial"]},
    )

    port = _find_free_port()
    cfg = AppConfig(
        mcp_host="127.0.0.1",
        mcp_port=port,
        translator_provider="free",
        web_dashboard_enabled=True,
    )
    state = AppState(cfg, data_dir=tmp_path)
    state.set_ocr_region(Region(100, 500, 640, 120), auto_enable=True)
    translator = TranslationEngine(cfg, state)
    translator._http_get_json = lambda url, headers=None: [[["模拟译文", "mock"]]]  # type: ignore[method-assign]

    class StubCapturer:
        def capture_to_file(self, save_path: Path, region=None, full_screen=False):
            save_path.parent.mkdir(parents=True, exist_ok=True)
            img = Image.new("RGB", (200, 60), color=(20, 30, 40))
            img.save(save_path, format="PNG")
            return save_path, img

    class StubOCR:
        def extract_text(self, img):
            return "Antigravity MCP Ready"

    ocr_worker = ScreenOCRWorker(
        cfg,
        state,
        translator,
        capturer=StubCapturer(),  # type: ignore[arg-type]
        ocr_engine=StubOCR(),  # type: ignore[arg-type]
    )

    server = BackgroundMCPServer(
        config=cfg,
        state=state,
        translator=translator,
        ocr_worker=ocr_worker,
    )
    assert server.start(wait_timeout=5.0) is True
    base_url = f"http://127.0.0.1:{port}"

    async def _exercise_mcp_and_http() -> None:
        streamable_client = getattr(mcp_client_mod, "streamable_http_client", None) or getattr(
            mcp_client_mod, "streamablehttp_client"
        )
        async with streamable_client(server.endpoint_url) as client_streams:
            read_stream, write_stream = client_streams[0], client_streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                # Verify all 19 tools are registered
                tools_resp = await session.list_tools()
                tool_names = {t.name for t in tools_resp.tools}
                expected_tools = {
                    "get_status",
                    "get_recent_transcript",
                    "search_transcript",
                    "capture_video_frame",
                    "push_overlay_subtitle",
                    "translate_text",
                    "lookup_word",
                    "add_vocab_word",
                    "list_vocab",
                    "add_bookmark",
                    "list_bookmarks",
                    "list_glossary",
                    "update_glossary",
                    "remove_glossary_term",
                    "control_capture",
                    "apply_scene_preset",
                    "summarize_recent_video",
                    "export_session_notes",
                    "translate_subtitle_file_tool",
                    "transcribe_video_file_tool",
                    "wait_for_new_subtitle",
                }
                assert expected_tools.issubset(tool_names)

                # Verify 5 MCP resources & 4 MCP prompts
                res_list = await session.list_resources()
                res_uris = {str(r.uri) for r in res_list.resources}
                assert "video://status" in res_uris
                assert "video://vocab" in res_uris

                prompts_list = await session.list_prompts()
                prompt_names = {p.name for p in prompts_list.prompts}
                assert {
                    "summarize_video_prompt",
                    "extract_vocab_prompt",
                    "explain_current_slide_prompt",
                    "build_domain_glossary_prompt",
                }.issubset(prompt_names)

                # Exercise core & new MCP tools
                res_upd = await session.call_tool(
                    "update_glossary", {"term": "Loopback", "translation": "音频回环"}
                )
                assert json.loads(res_upd.content[0].text)["ok"] is True

                res_push = await session.call_tool(
                    "push_overlay_subtitle",
                    {
                        "original": "WASAPI Loopback architecture",
                        "translated": "Windows 系统音频回环架构",
                        "pin_seconds": 3,
                    },
                )
                pushed_id = json.loads(res_push.content[0].text)["entry"]["id"]

                res_search = await session.call_tool("search_transcript", {"query": "回环架构"})
                assert json.loads(res_search.content[0].text)["count"] == 1

                res_bm = await session.call_tool("add_bookmark", {"note": "重点架构", "entry_id": pushed_id})
                assert json.loads(res_bm.content[0].text)["ok"] is True

                res_vocab = await session.call_tool(
                    "add_vocab_word",
                    {"word": "loopback", "context_sentence": "WASAPI loopback"},
                )
                assert json.loads(res_vocab.content[0].text)["ok"] is True

                res_preset = await session.call_tool("apply_scene_preset", {"preset": "tech"})
                assert json.loads(res_preset.content[0].text)["status"]["scene_preset"] == "tech"

                res_cap = await session.call_tool("capture_video_frame", {"full_screen": False})
                cap_data = json.loads(res_cap.content[0].text)
                assert cap_data["ocr_text"] == "Antigravity MCP Ready"
                assert Path(cap_data["image_path"]).exists()

                res_exp = await session.call_tool("export_session_notes", {"format": "markdown"})
                exp_data = json.loads(res_exp.content[0].text)
                assert exp_data["ok"] is True
                assert Path(exp_data["file_path"]).exists()

                res_sum = await session.call_tool("summarize_recent_video", {"minutes": 10})
                assert json.loads(res_sum.content[0].text)["entry_count"] >= 1

                # Read a live MCP Resource
                read_res = await session.read_resource("video://glossary")
                assert "音频回环" in read_res.contents[0].text

                # Long-poll wait_for_new_subtitle
                def _push_later() -> None:
                    time.sleep(0.12)
                    state.add_entry("audio", "Next sentence", "下一句话")

                t = threading.Thread(target=_push_later)
                t.start()
                res_wait = await session.call_tool(
                    "wait_for_new_subtitle",
                    {"after_id": pushed_id, "timeout_seconds": 3},
                )
                t.join()
                wait_data = json.loads(res_wait.content[0].text)
                assert wait_data["timed_out"] is False
                assert wait_data["entry"]["translated"] == "下一句话"

        # Exercise Web Companion Dashboard REST + Export + Live SSE Stream on the same server!
        async with httpx.AsyncClient(base_url=base_url, timeout=5.0) as client:
            r_dash = await client.get("/dashboard")
            assert r_dash.status_code == 200
            assert "实时视频翻译" in r_dash.text

            r_status = await client.get("/api/status")
            assert r_status.status_code == 200
            assert r_status.json()["scene_preset"] == "tech"

            r_lookup = await client.post("/api/vocab/lookup", json={"word": "latency", "save": True})
            assert r_lookup.status_code == 200
            assert r_lookup.json()["saved_to_vocab"] is True

            r_srt = await client.get("/api/export/srt")
            assert r_srt.status_code == 200
            assert "Windows 系统音频回环架构" in r_srt.text

            r_anki = await client.get("/api/export/anki")
            assert r_anki.status_code == 200
            assert "latency" in r_anki.text

            # Verify live SSE stream emits init and subsequent pushed entry
            received_events: list[str] = []

            async def _push_sse_entry() -> None:
                await asyncio.sleep(0.12)
                state.add_entry("audio", "Live SSE check", "实时推送测试")

            push_task = asyncio.create_task(_push_sse_entry())
            async with client.stream("GET", "/api/stream") as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if line:
                        received_events.append(line)
                    if "实时推送测试" in line:
                        break
            await push_task
            joined = "\n".join(received_events)
            assert "event: init" in joined
            assert "event: entry" in joined
            assert "实时推送测试" in joined

    try:
        asyncio.run(_exercise_mcp_and_http())
    finally:
        server.stop()
