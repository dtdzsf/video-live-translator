"""Live local/LAN Web Companion Dashboard with SSE feed, flashcard quiz, glossary packs & cross-video archive."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Route

from .analytics import compute_learning_insights
from .config import AppConfig
from .exporter import render_html, render_markdown, render_srt
from .glossary_packs import list_glossary_packs
from .presets import list_presets
from .session_archive import SessionArchive
from .state import AppState, TranscriptEntry
from .summarizer import summarize_session
from .translator import TranslationEngine


def create_dashboard_routes(
    config: AppConfig,
    state: AppState,
    translator: TranslationEngine,
    mcp_config_snippet: str,
) -> list[Route]:
    """Build Starlette routes for /dashboard, SSE live stream, flashcards, archive search & exports."""

    archive = SessionArchive(state.data_dir)

    async def root_redirect(_request: Request) -> Response:
        return RedirectResponse(url="/dashboard")

    async def dashboard_page(_request: Request) -> Response:
        return HTMLResponse(_DASHBOARD_HTML)

    async def api_status(_request: Request) -> Response:
        payload = state.get_status_snapshot()
        payload["presets"] = list_presets()
        payload["glossary_packs"] = list_glossary_packs()
        payload["mcp_config_snippet"] = mcp_config_snippet
        return JSONResponse(payload)

    async def api_entries(request: Request) -> Response:
        q = request.query_params.get("q", "")
        source = request.query_params.get("source", "all")
        try:
            limit = max(1, min(500, int(request.query_params.get("limit", "150"))))
        except ValueError:
            limit = 150
        entries = (
            state.search_entries(q, source=source, limit=limit)
            if q
            else state.get_recent_entries(limit, source=source)
        )
        return JSONResponse({"entries": [e.to_dict() for e in entries], "total": len(entries)})

    async def api_stream(request: Request) -> Response:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)

        def _on_entry(entry: TranscriptEntry) -> None:
            def _put() -> None:
                if not queue.full():
                    queue.put_nowait({"type": "entry", "data": entry.to_dict()})

            loop.call_soon_threadsafe(_put)

        def _on_status(snap: dict[str, Any]) -> None:
            def _put() -> None:
                if not queue.full():
                    queue.put_nowait({"type": "status", "data": snap})

            loop.call_soon_threadsafe(_put)

        state.subscribe_entries(_on_entry)
        state.subscribe_status(_on_status)

        async def event_gen():
            try:
                init_payload = {
                    "status": state.get_status_snapshot(),
                    "entries": [e.to_dict() for e in state.get_recent_entries(80)],
                }
                yield f"event: init\ndata: {json.dumps(init_payload, ensure_ascii=False)}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"event: {msg['type']}\ndata: {json.dumps(msg['data'], ensure_ascii=False)}\n\n"
                    except asyncio.TimeoutError:
                        yield f"event: ping\ndata: {json.dumps({'audio_level': state.get_status_snapshot()['audio_level']})}\n\n"
            finally:
                state.unsubscribe_entries(_on_entry)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def api_control(request: Request) -> Response:
        body = await request.json()
        if "scene_preset" in body and body["scene_preset"]:
            try:
                snap = state.apply_scene_preset(str(body["scene_preset"]))
                return JSONResponse(snap)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)

        snap = state.set_controls(
            audio_enabled=body.get("audio_enabled"),
            ocr_enabled=body.get("ocr_enabled"),
            paused=body.get("paused"),
            tts_enabled=body.get("tts_enabled"),
            click_through=body.get("click_through"),
            clipboard_enabled=body.get("clipboard_enabled"),
        )
        return JSONResponse(snap)

    async def api_push(request: Request) -> Response:
        body = await request.json()
        translated = str(body.get("translated") or "").strip()
        original = str(body.get("original") or "").strip()
        pin_seconds = int(body.get("pin_seconds") or 6)
        if not translated:
            return JSONResponse({"error": "translated 不能为空"}, status_code=400)
        entry = state.add_entry("mcp", original=original, translated=translated, pin_seconds=pin_seconds)
        return JSONResponse({"ok": True, "entry": entry.to_dict()})

    async def api_bookmarks_get(_request: Request) -> Response:
        return JSONResponse({"bookmarks": [b.to_dict() for b in state.list_bookmarks(100)]})

    async def api_bookmarks_post(request: Request) -> Response:
        body = await request.json()
        note = str(body.get("note") or "")
        entry_id = body.get("entry_id")
        bm = state.add_bookmark(note=note, entry_id=int(entry_id) if entry_id is not None else None)
        return JSONResponse({"ok": True, "bookmark": bm.to_dict()})

    async def api_vocab_get(request: Request) -> Response:
        q = request.query_params.get("q", "")
        items = [v.to_dict() for v in state.vocab.list_entries(limit=200, query=q)]
        return JSONResponse({"vocab": items, "count": len(items)})

    async def api_vocab_lookup(request: Request) -> Response:
        body = await request.json()
        word = str(body.get("word") or "").strip()
        if not word:
            return JSONResponse({"error": "word 不能为空"}, status_code=400)
        try:
            res = translator.lookup_word(
                word,
                context_sentence=str(body.get("context_sentence") or ""),
                context_translation=str(body.get("context_translation") or ""),
                save_to_vocab=bool(body.get("save", False)),
                notes=str(body.get("notes") or ""),
            )
            return JSONResponse(res)
        except Exception as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_vocab_review(request: Request) -> Response:
        body = await request.json()
        word = str(body.get("word") or "").strip()
        mastered = bool(body.get("mastered", False))
        updated = state.vocab.record_review(word, mastered=mastered)
        if updated is None:
            return JSONResponse({"error": f"未找到单词: {word}"}, status_code=404)
        return JSONResponse({"ok": True, "vocab": updated.to_dict()})

    async def api_vocab_delete(request: Request) -> Response:
        word = request.path_params.get("word", "")
        removed = state.vocab.remove(word)
        return JSONResponse({"ok": True, "removed": removed})

    async def api_glossary_get(_request: Request) -> Response:
        return JSONResponse({"glossary": state.get_glossary(), "packs": list_glossary_packs()})

    async def api_glossary_post(request: Request) -> Response:
        body = await request.json()
        term = str(body.get("term") or "").strip()
        translation = str(body.get("translation") or "").strip()
        try:
            updated = state.set_glossary_term(term, translation)
            translator.clear_cache()
            return JSONResponse({"ok": True, "glossary": updated})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_glossary_pack_post(request: Request) -> Response:
        body = await request.json()
        pack_key = str(body.get("pack") or "").strip()
        try:
            info = state.merge_glossary_pack(pack_key)
            translator.clear_cache()
            return JSONResponse({"ok": True, **info, "glossary": state.get_glossary()})
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def api_glossary_delete(request: Request) -> Response:
        term = request.path_params.get("term", "")
        removed = state.remove_glossary_term(term)
        if removed:
            translator.clear_cache()
        return JSONResponse({"ok": True, "removed": removed})

    async def api_insights(_request: Request) -> Response:
        return JSONResponse(compute_learning_insights(state))

    async def api_sessions_list(_request: Request) -> Response:
        return JSONResponse({"sessions": archive.list_sessions(limit=30)})

    async def api_sessions_search(request: Request) -> Response:
        q = request.query_params.get("q", "")
        hits = archive.search_all_sessions(q, limit=40)
        return JSONResponse({"query": q, "count": len(hits), "hits": hits})

    async def api_summary(request: Request) -> Response:
        try:
            body = await request.json()
        except Exception:
            body = {}
        minutes = float(body.get("minutes") or 10.0)
        res = summarize_session(config, state, translator, minutes=minutes)
        return JSONResponse(res)

    async def api_export(request: Request) -> Response:
        fmt = (request.path_params.get("fmt") or "markdown").strip().lower()
        entries = state.get_all_entries()
        bookmarks = state.list_bookmarks(500)
        vocab = state.vocab.list_entries(500)
        glossary = state.get_glossary()

        if fmt == "srt":
            content = render_srt(entries, bilingual=True)
            return Response(
                content,
                media_type="text/plain; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="video_subtitles.srt"'},
            )
        if fmt in ("md", "markdown"):
            content = render_markdown(entries, bookmarks, vocab, glossary)
            return Response(
                content,
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="video_notes.md"'},
            )
        if fmt == "html":
            content = render_html(entries, bookmarks, vocab, glossary)
            return Response(
                content,
                media_type="text/html; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="video_report.html"'},
            )
        if fmt in ("anki", "tsv"):
            content = state.vocab.render_anki_tsv()
            return Response(
                content,
                media_type="text/tab-separated-values; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="anki_vocab.tsv"'},
            )
        return JSONResponse({"error": f"不支持的格式: {fmt}"}, status_code=400)

    return [
        Route("/", root_redirect, methods=["GET"]),
        Route("/dashboard", dashboard_page, methods=["GET"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/entries", api_entries, methods=["GET"]),
        Route("/api/stream", api_stream, methods=["GET"]),
        Route("/api/control", api_control, methods=["POST"]),
        Route("/api/push", api_push, methods=["POST"]),
        Route("/api/bookmarks", api_bookmarks_get, methods=["GET"]),
        Route("/api/bookmarks", api_bookmarks_post, methods=["POST"]),
        Route("/api/vocab", api_vocab_get, methods=["GET"]),
        Route("/api/vocab/lookup", api_vocab_lookup, methods=["POST"]),
        Route("/api/vocab/review", api_vocab_review, methods=["POST"]),
        Route("/api/vocab/{word:path}", api_vocab_delete, methods=["DELETE"]),
        Route("/api/glossary", api_glossary_get, methods=["GET"]),
        Route("/api/glossary", api_glossary_post, methods=["POST"]),
        Route("/api/glossary/packs", api_glossary_pack_post, methods=["POST"]),
        Route("/api/glossary/{term:path}", api_glossary_delete, methods=["DELETE"]),
        Route("/api/insights", api_insights, methods=["GET"]),
        Route("/api/sessions", api_sessions_list, methods=["GET"]),
        Route("/api/sessions/search", api_sessions_search, methods=["GET"]),
        Route("/api/summary", api_summary, methods=["POST"]),
        Route("/api/export/{fmt}", api_export, methods=["GET"]),
    ]


_DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>实时视频翻译 · 跨屏伴看仪表盘</title>
<style>
  :root {
    --bg: #0b1020; --panel: #121a2f; --card: #17213a; --border: #263455;
    --text: #f1f5f9; --muted: #94a3b8; --accent: #38bdf8; --gold: #facc15; --green: #34d399; --violet: #a78bfa; --amber: #fb923c;
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font-family:"Microsoft YaHei UI","Segoe UI",system-ui,sans-serif; }
  header { position:sticky; top:0; z-index:20; background:rgba(11,16,32,0.92); backdrop-filter:blur(10px); border-bottom:1px solid var(--border); padding:10px 16px; display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; }
  .brand { font-weight:700; font-size:15px; display:flex; align-items:center; gap:8px; }
  .dot { width:9px; height:9px; border-radius:50%; background:var(--green); display:inline-block; box-shadow:0 0 8px var(--green); }
  .controls { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
  button, select { background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:5px 9px; font-size:12px; cursor:pointer; }
  button:hover { border-color:var(--accent); }
  button.active { background:#0284c7; border-color:#7dd3fc; color:#fff; }
  main { max-width:1320px; margin:0 auto; padding:14px; display:grid; grid-template-columns: 1.65fr 1fr; gap:14px; }
  @media (max-width: 920px) { main { grid-template-columns: 1fr; } }
  .panel { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:13px; display:flex; flex-direction:column; gap:10px; }
  .panel h2 { margin:0; font-size:14px; color:var(--accent); display:flex; justify-content:space-between; align-items:center; gap:8px; }
  input[type="text"], input[type="search"] { width:100%; background:#0c1324; color:#fff; border:1px solid var(--border); border-radius:8px; padding:7px 10px; font-size:13px; }
  .feed { max-height:70vh; overflow-y:auto; display:flex; flex-direction:column; gap:9px; padding-right:4px; }
  .entry { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
  .entry-head { display:flex; justify-content:space-between; align-items:center; font-size:11px; color:var(--muted); margin-bottom:4px; }
  .badge { padding:2px 7px; border-radius:99px; font-weight:600; font-size:10px; }
  .badge-audio { background:#0c4a6e; color:#7dd3fc; }
  .badge-ocr { background:#064e3b; color:#6ee7b7; }
  .badge-mcp { background:#4c1d95; color:#ddd6fe; }
  .badge-clip { background:#7c2d12; color:#fdba74; }
  .orig { color:#cbd5e1; font-size:13px; line-height:1.5; margin-bottom:4px; }
  .word { cursor:pointer; border-radius:4px; padding:0 2px; transition:background .12s; }
  .word:hover { background:rgba(56,189,248,0.28); color:#fff; }
  .trans { color:#fff; font-size:16px; font-weight:600; line-height:1.45; }
  .row { display:flex; gap:6px; flex-wrap:wrap; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; }
  .chip { background:#0e1b33; border:1px solid #2b436e; color:#bae6fd; border-radius:99px; padding:3px 10px; font-size:12px; cursor:pointer; }
  .chip:hover { background:#0369a1; color:#fff; }
  .lookup-box { background:#0e172a; border:1px solid #334155; border-radius:10px; padding:10px; font-size:13px; display:none; }
  .lookup-box.show { display:block; }
  .small-list { max-height:185px; overflow-y:auto; display:flex; flex-direction:column; gap:6px; font-size:12px; }
  .small-item { background:#0e1629; border:1px solid #22304e; border-radius:8px; padding:7px 9px; display:flex; justify-content:space-between; gap:8px; align-items:flex-start; }
  .summary-out { white-space:pre-wrap; background:#0c1324; border:1px solid var(--border); border-radius:8px; padding:9px; font-size:12px; line-height:1.55; max-height:190px; overflow-y:auto; }
  a.dl { text-decoration:none; background:var(--card); color:var(--text); border:1px solid var(--border); border-radius:8px; padding:5px 9px; font-size:12px; }
  a.dl:hover { border-color:var(--green); color:var(--green); }
  /* Flashcard Quiz Modal */
  .modal-bg { position:fixed; inset:0; background:rgba(2,6,23,0.78); display:none; align-items:center; justify-content:center; z-index:50; padding:16px; }
  .modal-bg.open { display:flex; }
  .quiz-card { background:#111a30; border:1px solid #334155; border-radius:16px; max-width:520px; width:100%; padding:22px; display:flex; flex-direction:column; gap:14px; text-align:center; }
  .quiz-word { font-size:28px; font-weight:700; color:#38bdf8; }
  .quiz-ph { color:#93c5fd; font-size:14px; }
  .quiz-ans { background:#0b1326; border:1px solid #233354; border-radius:12px; padding:14px; min-height:76px; display:flex; flex-direction:column; justify-content:center; gap:6px; cursor:pointer; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>实时视频翻译 · 伴看台 <span id="statusMeta" style="font-size:12px;color:#94a3b8;font-weight:400;"></span></div>
  <div class="controls">
    <select id="presetSel" onchange="setPreset(this.value)">
      <option value="general">场景：通用视频</option>
      <option value="tech">场景：技术教程/PPT</option>
      <option value="anime">场景：动漫/电影</option>
      <option value="podcast">场景：播客/直播</option>
    </select>
    <button id="btnAudio" onclick="toggleCtrl('audio_enabled')">语音</button>
    <button id="btnOcr" onclick="toggleCtrl('ocr_enabled')">画面OCR</button>
    <button id="btnClip" onclick="toggleCtrl('clipboard_enabled')">剪贴板</button>
    <button id="btnTts" onclick="toggleCtrl('tts_enabled')">朗读</button>
    <button id="btnPause" onclick="toggleCtrl('paused')">暂停</button>
    <a class="dl" href="/api/export/srt">SRT</a>
    <a class="dl" href="/api/export/markdown">笔记MD</a>
    <a class="dl" href="/api/export/html">HTML</a>
    <a class="dl" href="/api/export/anki">Anki</a>
    <button onclick="copyAllSubtitles()">复制全场</button>
  </div>
</header>

<main>
  <section class="panel">
    <h2>
      <span>实时双语字幕流（点任意英文词即查即收）</span>
      <label style="font-size:12px;color:#94a3b8;font-weight:400;"><input type="checkbox" id="autoScroll" checked /> 自动滚动</label>
    </h2>
    <input type="search" id="searchInput" placeholder="搜索本场字幕原文或译文..." oninput="renderFeed()" />
    <div class="lookup-box" id="lookupBox"></div>
    <div class="feed" id="feed"></div>
  </section>

  <aside style="display:flex;flex-direction:column;gap:12px;">
    <section class="panel">
      <h2><span>生词本 & 闪卡自测</span><div class="row"><button onclick="openQuiz()">闪卡自测</button><button onclick="loadInsights()">推荐生词</button></div></h2>
      <div class="chips" id="suggestedChips"></div>
      <div class="small-list" id="vocabList"></div>
    </section>

    <section class="panel">
      <h2><span>专业术语表（支持一键加载行业包）</span></h2>
      <div class="chips">
        <span class="chip" onclick="loadPack('ai_llm')">+ AI/大模型</span>
        <span class="chip" onclick="loadPack('software_dev')">+ 软件架构</span>
        <span class="chip" onclick="loadPack('finance_econ')">+ 金融经济</span>
        <span class="chip" onclick="loadPack('gaming_acg')">+ 游戏动漫</span>
      </div>
      <div class="row">
        <input type="text" id="gTerm" placeholder="原文术语" style="flex:1;" />
        <input type="text" id="gTrans" placeholder="指定译文" style="flex:1;" />
        <button onclick="addGlossary()">添加</button>
      </div>
      <div class="small-list" id="glossaryList"></div>
    </section>

    <section class="panel">
      <h2><span>跨视频历史记忆检索</span></h2>
      <div class="row">
        <input type="search" id="archiveQuery" placeholder="搜以前看过的视频字幕..." style="flex:1;" onkeydown="if(event.key==='Enter')searchArchive()" />
        <button onclick="searchArchive()">搜索</button>
      </div>
      <div class="small-list" id="archiveResults"></div>
    </section>

    <section class="panel">
      <h2><span>一键阶段摘要 & 悬浮窗推送</span><button onclick="genSummary()">最近10分钟摘要</button></h2>
      <div class="summary-out" id="summaryOut">点击右上角按钮生成摘要，或下方直接向电脑悬浮窗推笔记。</div>
      <div class="row">
        <input type="text" id="pushInput" placeholder="推一条精翻或笔记到桌面悬浮窗..." style="flex:1;" />
        <button onclick="pushOverlay()">推送</button>
      </div>
    </section>

    <section class="panel">
      <h2><span>高光收藏</span><button onclick="addBookmark()">★ 收藏最新一句</button></h2>
      <div class="small-list" id="bookmarkList"></div>
    </section>
  </aside>
</main>

<!-- Flashcard Quiz Modal -->
<div class="modal-bg" id="quizModal">
  <div class="quiz-card">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <span id="quizProgress" style="color:#94a3b8;font-size:12px;">0 / 0</span>
      <button onclick="closeQuiz()">关闭</button>
    </div>
    <div class="quiz-word" id="quizWord"></div>
    <div class="quiz-ph" id="quizPh"></div>
    <div style="color:#cbd5e1;font-size:13px;" id="quizCtx"></div>
    <div class="quiz-ans" id="quizAns" onclick="revealQuiz()">点击显示释义</div>
    <div class="row" style="justify-content:center;">
      <button onclick="gradeQuiz(false)" style="border-color:#fb923c;color:#fdba74;">再练一次</button>
      <button onclick="gradeQuiz(true)" style="border-color:#34d399;color:#6ee7b7;">已记住 ✓</button>
    </div>
  </div>
</div>

<script>
let entries = [];
let statusState = {};
let vocabCache = [];
let quizIdx = 0;
let quizRevealed = false;

function esc(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function tokenizeWords(text, orig, trans) {
  return esc(text).replace(/([A-Za-z][A-Za-z0-9'\-]{2,})/g, (m) => {
    const safeOrig = encodeURIComponent(orig || '');
    const safeTrans = encodeURIComponent(trans || '');
    return `<span class="word" onclick="lookupWord('${m}', '${safeOrig}', '${safeTrans}')">${m}</span>`;
  });
}

function renderStatus(s) {
  statusState = s || {};
  document.getElementById('presetSel').value = s.scene_preset || 'general';
  document.getElementById('btnAudio').classList.toggle('active', !!s.audio_enabled);
  document.getElementById('btnOcr').classList.toggle('active', !!s.ocr_enabled);
  document.getElementById('btnClip').classList.toggle('active', !!s.clipboard_enabled);
  document.getElementById('btnTts').classList.toggle('active', !!s.tts_enabled);
  document.getElementById('btnPause').classList.toggle('active', !!s.paused);
  document.getElementById('btnPause').textContent = s.paused ? '继续' : '暂停';
  document.getElementById('statusMeta').textContent = `引擎:${s.translator_provider || 'free'} · MCP:${s.mcp_status || ''} · 字幕:${s.history_count || 0}`;
}

function renderFeed() {
  const q = (document.getElementById('searchInput').value || '').trim().toLowerCase();
  const container = document.getElementById('feed');
  const filtered = q ? entries.filter(e => (e.original + ' ' + e.translated).toLowerCase().includes(q)) : entries;
  const labels = {audio:'语音', ocr:'画面', mcp:'反重力', clip:'剪贴板'};
  container.innerHTML = filtered.map(e => `
    <div class="entry">
      <div class="entry-head">
        <div><span class="badge badge-${esc(e.source)}">${labels[e.source] || e.source}</span> <span style="margin-left:6px;">${esc(e.time)}</span></div>
        <div class="row">
          ${e.original ? `<button onclick="speakText('${encodeURIComponent(e.original)}', 1.0)" style="padding:2px 6px;font-size:11px;" title="原速朗读跟读">🔊</button><button onclick="speakText('${encodeURIComponent(e.original)}', 0.78)" style="padding:2px 6px;font-size:11px;" title="慢速精听">0.8x</button>` : ''}
          <button onclick="addBookmark(${e.id})" style="padding:2px 7px;font-size:11px;">★ 收藏</button>
        </div>
      </div>
      ${e.original ? `<div class="orig">${tokenizeWords(e.original, e.original, e.translated)}</div>` : ''}
      <div class="trans">${esc(e.translated)}</div>
    </div>
  `).join('');
  if (document.getElementById('autoScroll').checked && !q) {
    container.scrollTop = container.scrollHeight;
  }
}

function speakText(encText, rate) {
  if (!('speechSynthesis' in window)) { alert('当前浏览器不支持语音朗读'); return; }
  const text = decodeURIComponent(encText || '');
  if (!text) return;
  window.speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.rate = rate || 1.0;
  window.speechSynthesis.speak(u);
}

async function copyAllSubtitles() {
  if (!entries.length) { alert('当前暂无字幕可复制'); return; }
  const text = entries.map(e => `[${e.time}] ${e.original ? e.original + '\n' : ''}${e.translated}`).join('\n\n');
  try {
    await navigator.clipboard.writeText(text);
    alert(`已复制本场共 ${entries.length} 条双语字幕，可直接粘贴到 Notion / Obsidian / 飞书。`);
  } catch (err) {
    prompt('请按 Ctrl+C 复制：', text);
  }
}

async function toggleCtrl(key) {
  const res = await fetch('/api/control', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({[key]: !statusState[key]})
  });
  renderStatus(await res.json());
}

async function setPreset(preset) {
  const res = await fetch('/api/control', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({scene_preset: preset})
  });
  renderStatus(await res.json());
}

async function lookupWord(word, encOrig, encTrans) {
  const box = document.getElementById('lookupBox');
  box.classList.add('show');
  box.innerHTML = `正在查询 <b>${esc(word)}</b> ...`;
  const orig = decodeURIComponent(encOrig || '');
  const trans = decodeURIComponent(encTrans || '');
  const res = await fetch('/api/vocab/lookup', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({word, context_sentence: orig, context_translation: trans, save: false})
  });
  const d = await res.json();
  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <div><b style="font-size:15px;color:#38bdf8;">${esc(d.word)}</b> <span style="color:#93c5fd;">${esc(d.phonetic || '')}</span> <span style="color:#94a3b8;">${esc(d.part_of_speech || '')}</span></div>
      <button onclick="saveVocab('${esc(d.word)}', '${encodeURIComponent(orig)}', '${encodeURIComponent(trans)}')">+ 加入生词本</button>
    </div>
    <div style="margin-top:6px;font-weight:600;">${esc(d.meaning || '')}</div>
    ${(d.definitions || []).length ? `<div style="margin-top:4px;color:#94a3b8;font-size:12px;">${d.definitions.map(esc).join('<br>')}</div>` : ''}
  `;
}

async function saveVocab(word, encOrig, encTrans) {
  await fetch('/api/vocab/lookup', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({word, context_sentence: decodeURIComponent(encOrig||''), context_translation: decodeURIComponent(encTrans||''), save: true})
  });
  loadVocab();
  loadInsights();
}

async function loadInsights() {
  const d = await (await fetch('/api/insights')).json();
  const chips = document.getElementById('suggestedChips');
  const words = d.suggested_new_words || [];
  chips.innerHTML = words.length ? words.slice(0, 8).map(w =>
    `<span class="chip" onclick="lookupWord('${esc(w.word)}', '${encodeURIComponent(w.example_original)}', '${encodeURIComponent(w.example_translated)}')">+ ${esc(w.word)} (${w.occurrences})</span>`
  ).join('') : '<span style="color:#64748b;font-size:12px;">播放外语视频后自动推荐高频生词</span>';
}

async function loadPack(pack) {
  await fetch('/api/glossary/packs', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({pack})
  });
  loadGlossary();
}

async function searchArchive() {
  const q = document.getElementById('archiveQuery').value.trim();
  if (!q) return;
  const d = await (await fetch('/api/sessions/search?q=' + encodeURIComponent(q))).json();
  const box = document.getElementById('archiveResults');
  box.innerHTML = (d.hits || []).length ? d.hits.slice(0, 20).map(h =>
    `<div class="small-item"><div><span style="color:#93c5fd;">${esc(h.session)} [${esc(h.time)}]</span><div>${esc(h.translated)}</div><div style="color:#94a3b8;">${esc(h.original)}</div></div></div>`
  ).join('') : '<div style="color:#64748b;">历史记录中未找到匹配内容</div>';
}

async function pushOverlay() {
  const input = document.getElementById('pushInput');
  const val = input.value.trim();
  if (!val) return;
  await fetch('/api/push', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({translated: val, original: 'Web 伴看台推送', pin_seconds: 8})
  });
  input.value = '';
}

async function addGlossary() {
  const term = document.getElementById('gTerm').value.trim();
  const translation = document.getElementById('gTrans').value.trim();
  if (!term || !translation) return;
  await fetch('/api/glossary', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({term, translation})
  });
  document.getElementById('gTerm').value = '';
  document.getElementById('gTrans').value = '';
  loadGlossary();
}

async function delGlossary(term) {
  await fetch('/api/glossary/' + encodeURIComponent(term), {method:'DELETE'});
  loadGlossary();
}

async function loadGlossary() {
  const d = await (await fetch('/api/glossary')).json();
  const list = document.getElementById('glossaryList');
  const pairs = Object.entries(d.glossary || {});
  list.innerHTML = pairs.length ? pairs.map(([k, v]) =>
    `<div class="small-item"><span><b>${esc(k)}</b> → ${esc(v)}</span><button onclick="delGlossary('${esc(k)}')">删</button></div>`
  ).join('') : '<div style="color:#64748b;">点击上方行业包一键导入或手动添加术语</div>';
}

async function loadVocab() {
  const d = await (await fetch('/api/vocab')).json();
  vocabCache = d.vocab || [];
  const list = document.getElementById('vocabList');
  list.innerHTML = vocabCache.length ? vocabCache.slice(0, 30).map(v =>
    `<div class="small-item"><div><b>${esc(v.word)}</b> <span style="color:#93c5fd;">${esc(v.phonetic||'')}</span> ${v.mastered ? '<span style="color:#34d399;">✓已掌握</span>' : ''}<div>${esc(v.meaning)}</div></div></div>`
  ).join('') : '<div style="color:#64748b;">点击左侧字幕单词即可收词</div>';
}

function openQuiz() {
  if (!vocabCache.length) { alert('生词本为空，先点击字幕单词加入生词吧！'); return; }
  quizIdx = 0;
  document.getElementById('quizModal').classList.add('open');
  renderQuizCard();
}

function closeQuiz() {
  document.getElementById('quizModal').classList.remove('open');
  loadVocab();
}

function renderQuizCard() {
  const item = vocabCache[quizIdx % vocabCache.length];
  quizRevealed = false;
  document.getElementById('quizProgress').textContent = `${(quizIdx % vocabCache.length) + 1} / ${vocabCache.length}`;
  document.getElementById('quizWord').textContent = item.word;
  document.getElementById('quizPh').textContent = item.phonetic || '';
  document.getElementById('quizCtx').textContent = item.context_sentence || '';
  document.getElementById('quizAns').textContent = '点击此处显示释义';
}

function revealQuiz() {
  const item = vocabCache[quizIdx % vocabCache.length];
  quizRevealed = true;
  document.getElementById('quizAns').innerHTML = `<div style="font-size:18px;font-weight:700;color:#fff;">${esc(item.meaning)}</div><div style="color:#94a3b8;font-size:12px;">${esc(item.context_translation || item.notes || '')}</div>`;
}

async function gradeQuiz(mastered) {
  const item = vocabCache[quizIdx % vocabCache.length];
  await fetch('/api/vocab/review', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({word: item.word, mastered})
  });
  quizIdx += 1;
  renderQuizCard();
}

async function addBookmark(entryId) {
  await fetch('/api/bookmarks', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({entry_id: entryId ?? null, note: ''})
  });
  loadBookmarks();
}

async function loadBookmarks() {
  const d = await (await fetch('/api/bookmarks')).json();
  const list = document.getElementById('bookmarkList');
  list.innerHTML = (d.bookmarks || []).length ? d.bookmarks.slice(0, 20).map(b =>
    `<div class="small-item"><div><span style="color:#facc15;">[${esc(b.time)}]</span> ${esc(b.translated)}</div></div>`
  ).join('') : '<div style="color:#64748b;">暂无收藏</div>';
}

async function genSummary() {
  const box = document.getElementById('summaryOut');
  box.textContent = '正在生成摘要...';
  const d = await (await fetch('/api/summary', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({minutes: 10})
  })).json();
  box.textContent = d.summary || '暂无内容';
}

function connectSSE() {
  const es = new EventSource('/api/stream');
  es.addEventListener('init', ev => {
    const d = JSON.parse(ev.data);
    entries = d.entries || [];
    renderStatus(d.status || {});
    renderFeed();
    loadInsights();
  });
  es.addEventListener('entry', ev => {
    entries.push(JSON.parse(ev.data));
    if (entries.length > 500) entries.shift();
    renderFeed();
  });
  es.addEventListener('status', ev => renderStatus(JSON.parse(ev.data)));
}

connectSSE();
loadGlossary();
loadVocab();
loadBookmarks();
</script>
</body>
</html>
"""
