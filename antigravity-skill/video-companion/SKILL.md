---
name: video-companion
description: Use the local video-translator MCP server to act as a real-time video watching, translation, terminology, vocabulary, and study-note companion on Windows.
---

# Video Companion Skill (Antigravity + Video Live Translator MCP)

When the user asks for help while watching a video, stream, lecture, or course on their Windows PC and the `video-translator` MCP server is connected, follow this workflow:

## 1. Quick Orientation
- Call `get_status` or read resource `video://status` when you need to know whether audio loopback ASR or screen OCR is active, which scene preset is loaded, or how many subtitles/bookmarks exist.
- Use `get_recent_transcript` for the latest dialogue and `search_transcript` to jump back to an earlier topic in the same video.

## 2. Answering "What did they just say / explain this slide?"
1. Call `get_recent_transcript(count=12)` to understand the spoken context.
2. If the user refers to visuals, slides, code, diagrams, or on-screen text, also call `capture_video_frame(full_screen=False, run_ocr=True)` (use `full_screen=True` if no OCR region is locked) and inspect the returned `image_path` / `ocr_text`.
3. Provide a clear, concise Chinese explanation in chat, **and** push a 1-sentence distilled takeaway to the user's floating subtitle bar via `push_overlay_subtitle(translated=..., original=..., pin_seconds=8)`.

## 3. Making Live Subtitles Smarter (Domain Glossary)
- Whenever you notice recurring mistranslated jargon, proper nouns, frameworks, or names in the transcript, proactively offer or call `update_glossary(term, translation)`, or load a curated domain pack with `load_glossary_pack` (`ai_llm`, `software_dev`, `finance_econ`, `gaming_acg`).
- Updating the glossary persists to `data/glossary.json` and clears the local translator cache immediately so subsequent live subtitles become accurate right away.

## 4. Language Learning, Cross-Video Memory & Study Wrap-Up
- Use `get_learning_insights` to inspect speaking pace and high-frequency unfamiliar words not yet in the user's vocabulary book.
- Use `lookup_word` / `add_vocab_word` to record useful idioms or unfamiliar words along with the exact video context sentence for Anki review.
- Use `add_bookmark` when the user highlights a key takeaway.
- Use `list_past_sessions` and `search_all_sessions` when the user asks about something they watched in an earlier video.
- At the end of a video or section, call `summarize_recent_video` and `export_session_notes(format="markdown")` (or `"srt"`, `"html"`, `"anki"`) so the user keeps permanent notes.
- For downloaded local subtitle or video files, use `translate_subtitle_file_tool` or `transcribe_video_file_tool`.

## 5. Hands-Free Control
- Switch presets on request via `apply_scene_preset` (`general`, `tech`, `anime`, `podcast`).
- Toggle capture, clipboard watch, Windows TTS read-aloud, or overlay click-through via `control_capture`.
