"""Built-in Antigravity MCP Server (Streamable HTTP + Web Dashboard & Stdio transports)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any, Optional

from .config import AppConfig
from .exporter import export_session
from .presets import list_presets
from .screen_ocr import ScreenOCRWorker
from .state import AppState
from .summarizer import summarize_session
from .translator import TranslationEngine, TranslationError
from .web_dashboard import create_dashboard_routes

logger = logging.getLogger(__name__)


def _create_mcp_instance(config: AppConfig, instructions: str) -> tuple[Any, bool]:
    """Instantiate MCPServer (mcp 2.x) with fallback to FastMCP (mcp 1.x)."""
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer(name="video-translator", instructions=instructions), True
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        return (
            FastMCP(
                name="video-translator",
                instructions=instructions,
                host=config.effective_bind_host(),
                port=config.mcp_port,
                stateless_http=True,
                json_response=True,
            ),
            False,
        )


def build_mcp_server(
    config: AppConfig,
    state: AppState,
    translator: TranslationEngine,
    ocr_worker: Optional[ScreenOCRWorker] = None,
) -> tuple[Any, bool]:
    """Create and register all video-translator MCP tools, resources, and prompts."""
    instructions = (
        "Local Windows real-time video translator & study companion bridge. "
        "Use get_recent_transcript / search_transcript to read live spoken or OCR subtitles, "
        "capture_video_frame to grab and OCR the current video frame, "
        "push_overlay_subtitle to display refined translations or explanations on the floating subtitle bar, "
        "update_glossary to improve ongoing real-time translation accuracy, "
        "add_vocab_word / add_bookmark to save vocabulary and key highlights, "
        "and export_session_notes to generate SRT, Markdown, HTML, or Anki study decks."
    )
    mcp, is_v2 = _create_mcp_instance(config, instructions)

    # ==================================================================
    # MCP TOOLS (19 tools)
    # ==================================================================
    @mcp.tool()
    def get_status() -> str:
        """获取本地实时视频翻译软件的运行状态（音频/画面状态、场景预设、Web伴看台地址、生词/收藏/术语计数）。"""
        payload = state.get_status_snapshot()
        payload["available_presets"] = [p["key"] for p in list_presets()]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @mcp.tool()
    def get_recent_transcript(count: int = 15, source: str = "all") -> str:
        """获取最近识别并翻译的视频字幕记录。

        Args:
            count: 返回最近多少条记录（1~100，默认 15）。
            source: 过滤来源，可选 "all"、"audio"（语音听译）、"ocr"（画面字幕）、"mcp"（反重力推送）。
        """
        clamped = max(1, min(100, int(count)))
        entries = state.get_recent_entries(count=clamped, source=source)
        return json.dumps(
            {
                "count": len(entries),
                "latest_id": state.get_latest_id(),
                "entries": [e.to_dict() for e in entries],
            },
            ensure_ascii=False,
            indent=2,
        )

    @mcp.tool()
    def search_transcript(query: str, source: str = "all", limit: int = 25) -> str:
        """在本场视频的全部历史字幕（原文和译文）中按关键词全文检索。"""
        clamped = max(1, min(100, int(limit)))
        hits = state.search_entries(query=query, source=source, limit=clamped)
        return json.dumps(
            {
                "query": query,
                "count": len(hits),
                "entries": [e.to_dict() for e in hits],
            },
            ensure_ascii=False,
            indent=2,
        )

    @mcp.tool()
    def capture_video_frame(full_screen: bool = False, run_ocr: bool = True) -> str:
        """抓取当前正在观看的视频画面（优先抓取已框选的字幕/视频区域，也可抓全屏）并执行离线 OCR。

        返回的 image_path 是本机保存的 PNG 图片路径，可直接查看图片内容进行多模态分析或精翻。
        """
        if ocr_worker is None:
            return json.dumps({"error": "画面采集模块未初始化"}, ensure_ascii=False)
        try:
            result = ocr_worker.capture_and_ocr_once(
                full_screen=bool(full_screen),
                run_ocr=bool(run_ocr),
            )
            return json.dumps(result, ensure_ascii=False, indent=2)
        except Exception as exc:
            return json.dumps({"error": f"截屏失败: {exc}"}, ensure_ascii=False)

    @mcp.tool()
    def push_overlay_subtitle(
        translated: str,
        original: str = "",
        pin_seconds: int = 6,
    ) -> str:
        """将反重力给出的精翻译文、术语解释或伴看笔记直接推送到用户的桌面悬浮字幕窗显示。"""
        clean_trans = (translated or "").strip()
        if not clean_trans:
            return json.dumps({"error": "translated 不能为空"}, ensure_ascii=False)
        entry = state.add_entry(
            source="mcp",
            original=original.strip(),
            translated=clean_trans,
            pin_seconds=max(0, min(60, int(pin_seconds))),
        )
        return json.dumps({"ok": True, "entry": entry.to_dict()}, ensure_ascii=False)

    @mcp.tool()
    def translate_text(text: str, show_on_overlay: bool = False) -> str:
        """使用本地快路径翻译引擎（结合当前术语表与上下文）翻译指定文本。"""
        clean = (text or "").strip()
        if not clean:
            return json.dumps({"error": "text 不能为空"}, ensure_ascii=False)
        try:
            translated = translator.translate(clean)
        except TranslationError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        if show_on_overlay and translated:
            state.add_entry(source="mcp", original=clean, translated=translated, pin_seconds=5)
        return json.dumps(
            {"original": clean, "translated": translated, "provider": config.translator_provider},
            ensure_ascii=False,
        )

    @mcp.tool()
    def lookup_word(
        word: str,
        context_sentence: str = "",
        save_to_vocab: bool = False,
        notes: str = "",
    ) -> str:
        """查询视频中的生词（获取音标、英文词典释义与中文译义），可选直接存入生词本（支持导出 Anki）。"""
        try:
            res = translator.lookup_word(
                word,
                context_sentence=context_sentence,
                save_to_vocab=bool(save_to_vocab),
                notes=notes,
            )
            return json.dumps(res, ensure_ascii=False, indent=2)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    def add_vocab_word(
        word: str,
        meaning: str = "",
        context_sentence: str = "",
        context_translation: str = "",
        notes: str = "",
    ) -> str:
        """向用户的视频生词本新增/更新一条单词记录（如未提供 meaning 会自动查询翻译与音标）。"""
        clean_word = (word or "").strip()
        if not clean_word:
            return json.dumps({"error": "word 不能为空"}, ensure_ascii=False)
        if not meaning.strip():
            res = translator.lookup_word(
                clean_word,
                context_sentence=context_sentence,
                context_translation=context_translation,
                save_to_vocab=True,
                notes=notes,
            )
            return json.dumps({"ok": True, "vocab": res}, ensure_ascii=False, indent=2)

        entry = state.vocab.upsert(
            clean_word,
            meaning,
            context_sentence=context_sentence,
            context_translation=context_translation,
            notes=notes,
        )
        return json.dumps({"ok": True, "vocab": entry.to_dict()}, ensure_ascii=False, indent=2)

    @mcp.tool()
    def list_vocab(limit: int = 50, query: str = "") -> str:
        """列出用户生词本中的词条（支持按关键词搜索）。"""
        items = state.vocab.list_entries(limit=max(1, min(500, int(limit))), query=query)
        return json.dumps(
            {"count": len(items), "entries": [v.to_dict() for v in items]},
            ensure_ascii=False,
            indent=2,
        )

    @mcp.tool()
    def add_bookmark(note: str = "", entry_id: Optional[int] = None) -> str:
        """收藏视频中的高光时刻（默认收藏最新一条字幕，自动附带前后语境）。"""
        bm = state.add_bookmark(note=note, entry_id=entry_id)
        return json.dumps({"ok": True, "bookmark": bm.to_dict()}, ensure_ascii=False, indent=2)

    @mcp.tool()
    def list_bookmarks(limit: int = 30) -> str:
        """列出已收藏的视频高光时刻列表。"""
        items = state.list_bookmarks(limit=max(1, min(200, int(limit))))
        return json.dumps(
            {"count": len(items), "bookmarks": [b.to_dict() for b in items]},
            ensure_ascii=False,
            indent=2,
        )

    @mcp.tool()
    def list_glossary() -> str:
        """查看当前生效的专业术语表（原文 -> 指定译文）。"""
        return json.dumps(state.get_glossary(), ensure_ascii=False, indent=2)

    @mcp.tool()
    def update_glossary(term: str, translation: str) -> str:
        """新增或更新专业术语映射并持久化；后续实时语音/画面翻译会立刻采用该译法。"""
        try:
            updated = state.set_glossary_term(term, translation)
            translator.clear_cache()
            return json.dumps(
                {"ok": True, "term": term.strip(), "translation": translation.strip(), "total": len(updated)},
                ensure_ascii=False,
            )
        except ValueError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    def remove_glossary_term(term: str) -> str:
        """从术语表中删除指定术语。"""
        removed = state.remove_glossary_term(term)
        if removed:
            translator.clear_cache()
        return json.dumps({"ok": True, "removed": removed, "term": term.strip()}, ensure_ascii=False)

    @mcp.tool()
    def control_capture(
        audio_enabled: Optional[bool] = None,
        ocr_enabled: Optional[bool] = None,
        paused: Optional[bool] = None,
        tts_enabled: Optional[bool] = None,
        click_through: Optional[bool] = None,
        clipboard_enabled: Optional[bool] = None,
    ) -> str:
        """控制本地实时翻译软件的开关（语音听译、画面 OCR、暂停、Windows 语音朗读、悬浮窗鼠标穿透、剪贴板监听）。"""
        snapshot = state.set_controls(
            audio_enabled=audio_enabled,
            ocr_enabled=ocr_enabled,
            paused=paused,
            tts_enabled=tts_enabled,
            click_through=click_through,
            clipboard_enabled=clipboard_enabled,
        )
        return json.dumps(snapshot, ensure_ascii=False, indent=2)

    @mcp.tool()
    def apply_scene_preset(preset: str) -> str:
        """一键切换视频场景预设，自动优化断句、OCR 灵敏度与字幕风格。可选: general, tech, anime, podcast。"""
        try:
            snapshot = state.apply_scene_preset(preset)
            return json.dumps({"ok": True, "status": snapshot}, ensure_ascii=False, indent=2)
        except ValueError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    def load_glossary_pack(pack: str) -> str:
        """一键导入内置专业术语包到当前术语表。可选: ai_llm, software_dev, finance_econ, gaming_acg。"""
        try:
            info = state.merge_glossary_pack(pack)
            translator.clear_cache()
            return json.dumps({"ok": True, **info}, ensure_ascii=False, indent=2)
        except ValueError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    def list_past_sessions(limit: int = 20) -> str:
        """列出历史观看记录（data/sessions/*.jsonl），含时长、字幕条数与首句预览。"""
        from .session_archive import SessionArchive

        archive = SessionArchive(state.data_dir)
        sessions = archive.list_sessions(limit=max(1, min(100, int(limit))))
        return json.dumps({"count": len(sessions), "sessions": sessions}, ensure_ascii=False, indent=2)

    @mcp.tool()
    def search_all_sessions(query: str, limit: int = 30) -> str:
        """跨历史视频记忆全局检索：在所有曾经看过的视频记录中搜索关键词。"""
        from .session_archive import SessionArchive

        archive = SessionArchive(state.data_dir)
        hits = archive.search_all_sessions(query=query, limit=max(1, min(100, int(limit))))
        return json.dumps({"query": query, "count": len(hits), "hits": hits}, ensure_ascii=False, indent=2)

    @mcp.tool()
    def load_past_session(session_name: str, limit: int = 60) -> str:
        """读取指定历史视频会话的字幕记录（用于回顾以前看过的视频或继续做笔记）。"""
        from .session_archive import SessionArchive

        archive = SessionArchive(state.data_dir)
        try:
            entries = archive.load_session(session_name, limit=max(1, min(300, int(limit))))
            return json.dumps(
                {"session": session_name, "count": len(entries), "entries": [e.to_dict() for e in entries]},
                ensure_ascii=False,
                indent=2,
            )
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    def get_learning_insights(max_suggestions: int = 12) -> str:
        """获取本场视频观看统计（语速、来源占比）以及尚未加入生词本的高频推荐生词。"""
        from .analytics import compute_learning_insights

        insights = compute_learning_insights(state, max_suggestions=max(1, min(50, int(max_suggestions))))
        return json.dumps(insights, ensure_ascii=False, indent=2)

    @mcp.tool()
    def summarize_recent_video(minutes: float = 10.0) -> str:
        """对最近 N 分钟的视频字幕生成结构化摘要与高频关键词。"""
        res = summarize_session(config, state, translator, minutes=float(minutes))
        return json.dumps(res, ensure_ascii=False, indent=2)

    @mcp.tool()
    def export_session_notes(format: str = "markdown", include_vocab: bool = True) -> str:
        """将当前观看会话导出为本地文件。

        Args:
            format: 导出格式，可选 "markdown"（学习笔记）、"srt"（双语字幕）、"html"（交互式暗黑报告）、"anki"（Anki 制表符词卡）。
            include_vocab: 导出 markdown/html 时是否包含生词本。
        """
        try:
            out_path = export_session(state, fmt=format, include_vocab=bool(include_vocab))
            return json.dumps(
                {"ok": True, "format": format, "file_path": str(out_path)},
                ensure_ascii=False,
                indent=2,
            )
        except ValueError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    def translate_subtitle_file_tool(
        input_path: str,
        output_path: str = "",
        bilingual: bool = True,
    ) -> str:
        """批量把本机的 .srt 或 .vtt 外文字幕文件结合当前专业术语表翻译成双语 .srt 字幕文件。"""
        from pathlib import Path as _Path
        from .subtitle_file import translate_subtitle_file

        try:
            res = translate_subtitle_file(
                input_path=_Path(input_path),
                translator=translator,
                output_path=_Path(output_path) if output_path.strip() else None,
                bilingual=bool(bilingual),
            )
            return json.dumps(res, ensure_ascii=False, indent=2)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    def transcribe_video_file_tool(
        media_path: str,
        output_path: str = "",
        bilingual: bool = True,
    ) -> str:
        """使用本机 faster-whisper 直接离线转写本地视频/音频文件（MP4/MKV/MP3/WAV）并生成双语 .srt 字幕。"""
        from pathlib import Path as _Path
        from .subtitle_file import transcribe_media_file

        try:
            res = transcribe_media_file(
                media_path=_Path(media_path),
                config=config,
                translator=translator,
                output_path=_Path(output_path) if output_path.strip() else None,
                bilingual=bool(bilingual),
            )
            return json.dumps(res, ensure_ascii=False, indent=2)
        except Exception as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    @mcp.tool()
    def wait_for_new_subtitle(
        after_id: int = 0,
        timeout_seconds: int = 25,
        source: str = "all",
    ) -> str:
        """长轮询等待下一条新识别的视频字幕（id > after_id），可用于连续伴看监听。"""
        clamped_timeout = max(1, min(60, int(timeout_seconds)))
        entry = state.wait_for_new_entry(
            after_id=int(after_id),
            timeout=float(clamped_timeout),
            source=source,
        )
        if entry is None:
            return json.dumps(
                {"timed_out": True, "latest_id": state.get_latest_id()},
                ensure_ascii=False,
            )
        return json.dumps(
            {"timed_out": False, "entry": entry.to_dict()},
            ensure_ascii=False,
            indent=2,
        )

    # ==================================================================
    # MCP RESOURCES (6 live read-only resources)
    # ==================================================================
    @mcp.resource("video://status")
    def resource_status() -> str:
        return json.dumps(state.get_status_snapshot(), ensure_ascii=False, indent=2)

    @mcp.resource("video://transcript/recent")
    def resource_recent_transcript() -> str:
        entries = state.get_recent_entries(count=30)
        return json.dumps([e.to_dict() for e in entries], ensure_ascii=False, indent=2)

    @mcp.resource("video://glossary")
    def resource_glossary() -> str:
        return json.dumps(state.get_glossary(), ensure_ascii=False, indent=2)

    @mcp.resource("video://vocab")
    def resource_vocab() -> str:
        return json.dumps([v.to_dict() for v in state.vocab.list_entries(100)], ensure_ascii=False, indent=2)

    @mcp.resource("video://bookmarks")
    def resource_bookmarks() -> str:
        return json.dumps([b.to_dict() for b in state.list_bookmarks(50)], ensure_ascii=False, indent=2)

    @mcp.resource("video://insights")
    def resource_insights() -> str:
        from .analytics import compute_learning_insights

        return json.dumps(compute_learning_insights(state), ensure_ascii=False, indent=2)

    # ==================================================================
    # MCP PROMPTS (4 one-click companion workflows)
    # ==================================================================
    @mcp.prompt()
    def summarize_video_prompt(minutes: int = 10) -> str:
        """总结最近一段正在观看的视频内容，并把核心结论推送到桌面悬浮窗。"""
        return (
            f"请调用 video-translator 的 get_recent_transcript 和 list_bookmarks 工具，"
            f"整理最近约 {minutes} 分钟视频的核心观点、关键细节和易错术语；"
            "最后用 push_overlay_subtitle 把一句话精华总结推到我的桌面悬浮窗（pin_seconds=10）。"
        )

    @mcp.prompt()
    def extract_vocab_prompt(count: int = 8) -> str:
        """从最近观看的视频字幕中提炼地道词汇与表达并批量写入生词本。"""
        return (
            f"请调用 get_recent_transcript 读取最近字幕，挑选最多 {count} 个最值得学习的专业词、地道短语或生词，"
            "逐条调用 add_vocab_word（附带精准中文释义与视频原句）存入生词本，完成后汇总给我。"
        )

    @mcp.prompt()
    def explain_current_slide_prompt() -> str:
        """截取当前视频画面（PPT/代码/图表），结合语音上下文做清晰中文讲解。"""
        return (
            "请先调用 capture_video_frame 抓取当前视频画面，并调用 get_recent_transcript(count=8) 获取刚讲的语音上下文；"
            "然后结合画面与语音清晰解释当前内容，并把最核心的一句翻译或结论通过 push_overlay_subtitle 显示到悬浮窗。"
        )

    @mcp.prompt()
    def build_domain_glossary_prompt(topic: str = "") -> str:
        """根据当前视频主题自动构建并写入专业术语表，提升实时翻译准确度。"""
        topic_hint = f"（视频主题：{topic}）" if topic else ""
        return (
            f"请先调用 get_recent_transcript(count=30) 和 list_glossary 分析当前视频内容{topic_hint}，"
            "识别容易直译失真的专有名词、缩写和行业术语，调用 update_glossary 批量写入准确中文译名，让后续实时字幕更准确。"
        )

    return mcp, is_v2


class BackgroundMCPServer:
    """Runs MCP Streamable HTTP + Live Web Companion Dashboard in one uvicorn daemon thread."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        translator: TranslationEngine,
        ocr_worker: Optional[ScreenOCRWorker] = None,
    ) -> None:
        self.config = config
        self.state = state
        self.translator = translator
        self.ocr_worker = ocr_worker

        self._thread: Optional[threading.Thread] = None
        self._uvicorn_server: Any = None
        self._started_event = threading.Event()
        self._startup_error: Optional[BaseException] = None

    @property
    def endpoint_url(self) -> str:
        return self.config.mcp_endpoint_url()

    @property
    def dashboard_url(self) -> str:
        return self.config.dashboard_url()

    def start(self, wait_timeout: float = 5.0) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        self._started_event.clear()
        self._startup_error = None
        self._thread = threading.Thread(
            target=self._serve,
            name="AntigravityMCPServer",
            daemon=True,
        )
        self._thread.start()
        self._started_event.wait(timeout=wait_timeout)
        return self._startup_error is None

    def stop(self) -> None:
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.state.set_component_status(mcp="已停止")

    def _serve(self) -> None:
        try:
            import uvicorn

            bind_host = self.config.effective_bind_host()
            mcp, is_v2 = build_mcp_server(
                config=self.config,
                state=self.state,
                translator=self.translator,
                ocr_worker=self.ocr_worker,
            )
            if is_v2:
                asgi_app = mcp.streamable_http_app(
                    streamable_http_path="/mcp",
                    json_response=True,
                    stateless_http=True,
                    host=bind_host,
                )
            else:
                asgi_app = mcp.streamable_http_app()

            if self.config.web_dashboard_enabled:
                snippet = build_antigravity_mcp_config_snippet(self.config)
                dash_routes = create_dashboard_routes(
                    config=self.config,
                    state=self.state,
                    translator=self.translator,
                    mcp_config_snippet=snippet,
                )
                asgi_app.router.routes.extend(dash_routes)

            uv_config = uvicorn.Config(
                asgi_app,
                host=bind_host,
                port=int(self.config.mcp_port),
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(uv_config)
            server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
            self._uvicorn_server = server

            async def _run() -> None:
                async def _notify_ready() -> None:
                    for _ in range(100):
                        if server.started:
                            self.state.set_component_status(mcp=f"运行中 :{self.config.mcp_port}")
                            self._started_event.set()
                            return
                        await asyncio.sleep(0.05)
                    self._started_event.set()

                watcher = asyncio.create_task(_notify_ready())
                try:
                    await server.serve()
                finally:
                    watcher.cancel()

            asyncio.run(_run())
        except BaseException as exc:  # pragma: no cover
            logger.exception("MCP server failed to start")
            self._startup_error = exc
            self.state.set_component_status(mcp=f"启动失败: {exc}")
            self._started_event.set()


def run_stdio_mcp_server(
    config: AppConfig,
    state: AppState,
    translator: TranslationEngine,
    ocr_worker: Optional[ScreenOCRWorker] = None,
) -> None:
    """Run MCP server on stdio (alternative transport for Antigravity stdio config)."""
    mcp, _is_v2 = build_mcp_server(
        config=config,
        state=state,
        translator=translator,
        ocr_worker=ocr_worker,
    )
    mcp.run(transport="stdio")


def build_antigravity_mcp_config_snippet(config: AppConfig) -> str:
    """Generate a ready-to-paste ~/.gemini/config/mcp_config.json snippet."""
    snippet = {
        "mcpServers": {
            "video-translator": {
                "serverUrl": config.mcp_endpoint_url(),
                "tools": {
                    "get_recent_transcript": {"eager": True},
                    "search_transcript": {"eager": True},
                    "capture_video_frame": {"eager": True},
                    "push_overlay_subtitle": {"eager": True},
                    "update_glossary": {"eager": True},
                    "add_vocab_word": {"eager": True},
                },
            }
        }
    }
    return json.dumps(snippet, ensure_ascii=False, indent=2)
