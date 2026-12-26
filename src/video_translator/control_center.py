"""Modern PySide6 desktop Control Center window for Video Live Translator."""

from __future__ import annotations

import html
import webbrowser
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSystemTrayIcon,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .config import AppConfig, save_config
from .presets import OVERLAY_THEMES, SCENE_PRESETS
from .state import AppState, TranscriptEntry


class ControlCenterWindow(QWidget):
    """Polished dark desktop launcher & live control panel that replaces the raw CMD console."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        overlay: Any,
        config_path: Path,
        app_icon: Any,
        on_quit: Callable[[], None],
    ) -> None:
        super().__init__()
        self.config = config
        self.state = state
        self.overlay = overlay
        self.config_path = config_path
        self._on_quit = on_quit
        self._entries: list[TranscriptEntry] = list(state.get_recent_entries(count=80))
        self._tray_hint_shown = False

        self.setWindowTitle("Video Live Translator · 实时视频翻译主控台")
        self.setWindowIcon(app_icon)
        self.resize(940, 640)
        self.setMinimumSize(780, 520)

        self._build_ui()
        self._apply_styles()

        # Subscribe to overlay's thread-safe UI bridge signals so both windows stay in sync.
        self.overlay.bridge.entry_received.connect(self._on_entry)
        self.overlay.bridge.status_updated.connect(self._on_status)
        self.overlay.bridge.audio_level_updated.connect(self._on_audio_level)

        self._on_status(self.state.get_status_snapshot())
        self._render_feed()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(12)

        # ---- Header ----
        header = QHBoxLayout()
        header.setSpacing(10)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Video Live Translator")
        title.setObjectName("AppTitle")
        subtitle = QLabel("Windows 实时视频翻译 · 悬浮双语字幕 · 跨屏 Web 伴看台 · Antigravity MCP")
        subtitle.setObjectName("AppSubtitle")
        title_col.addWidget(title)
        title_col.addWidget(subtitle)
        header.addLayout(title_col, stretch=1)

        self.overlay_toggle_btn = self._make_btn("隐藏悬浮窗", self._toggle_overlay)
        self.dash_btn = self._make_btn("Web 伴看台", self._open_dashboard, primary=True)
        self.study_btn = self._make_btn("历史 / 生词本", self.overlay.open_history_dialog)
        self.settings_btn = self._make_btn("设置 & MCP", self.overlay._open_settings)
        for btn in (self.overlay_toggle_btn, self.dash_btn, self.study_btn, self.settings_btn):
            header.addWidget(btn)
        root.addLayout(header)

        # ---- Status & Quick Controls Row ----
        top_grid = QGridLayout()
        top_grid.setSpacing(12)

        # Card 1: Capture Controls
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_layout = QVBoxLayout(ctrl_card)
        ctrl_layout.setContentsMargins(14, 12, 14, 12)
        ctrl_layout.setSpacing(8)

        ctrl_title = QLabel("实时采集与快捷操作")
        ctrl_title.setObjectName("SectionTitle")
        ctrl_layout.addWidget(ctrl_title)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.audio_btn = self._make_btn("🎙 语音听译", self._toggle_audio, checkable=True)
        self.ocr_btn = self._make_btn("🖼 画面 OCR", self._toggle_ocr, checkable=True)
        self.clip_btn = self._make_btn("📋 剪贴板", self._toggle_clipboard, checkable=True)
        self.tts_btn = self._make_btn("🔊 语音朗读", self._toggle_tts, checkable=True)
        for b in (self.audio_btn, self.ocr_btn, self.clip_btn, self.tts_btn):
            row1.addWidget(b)
        ctrl_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        self.region_btn = self._make_btn("框选字幕区 (Ctrl+Alt+S)", self.overlay.open_region_selector)
        self.snap_btn = self._make_btn("截图快译 (Ctrl+Alt+Q)", self.overlay.open_quick_snapshot_selector)
        self.lock_btn = self._make_btn("🖱 鼠标穿透", self.overlay.toggle_click_through, checkable=True)
        self.pause_btn = self._make_btn("⏸ 暂停", self.overlay.toggle_pause, checkable=True)
        for b in (self.region_btn, self.snap_btn, self.lock_btn, self.pause_btn):
            row2.addWidget(b)
        ctrl_layout.addLayout(row2)

        top_grid.addWidget(ctrl_card, 0, 0, 1, 2)

        # Card 2: Audio Meter & Scene/Theme
        env_card = QFrame()
        env_card.setObjectName("Card")
        env_layout = QVBoxLayout(env_card)
        env_layout.setContentsMargins(14, 12, 14, 12)
        env_layout.setSpacing(8)

        env_title = QLabel("运行状态与场景主题")
        env_title.setObjectName("SectionTitle")
        env_layout.addWidget(env_title)

        self.audio_status_label = QLabel("音频状态：初始化中...")
        self.audio_status_label.setObjectName("MetaText")
        self.audio_status_label.setWordWrap(True)
        env_layout.addWidget(self.audio_status_label)

        meter_row = QHBoxLayout()
        meter_lbl = QLabel("输入电平")
        meter_lbl.setObjectName("MetaText")
        self.audio_meter = QProgressBar()
        self.audio_meter.setRange(0, 100)
        self.audio_meter.setValue(0)
        self.audio_meter.setTextVisible(False)
        self.audio_meter.setFixedHeight(8)
        self.audio_meter.setObjectName("ControlAudioMeter")
        meter_row.addWidget(meter_lbl)
        meter_row.addWidget(self.audio_meter, stretch=1)
        env_layout.addLayout(meter_row)

        combo_row = QHBoxLayout()
        combo_row.setSpacing(8)
        self.preset_combo = QComboBox()
        for key, preset in SCENE_PRESETS.items():
            self.preset_combo.addItem(f"场景：{preset.name.split(' / ')[0]}", key)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)

        self.theme_combo = QComboBox()
        for key, theme in OVERLAY_THEMES.items():
            self.theme_combo.addItem(f"主题：{theme['name']}", key)
        self.theme_combo.currentIndexChanged.connect(self._on_theme_changed)

        combo_row.addWidget(self.preset_combo, stretch=1)
        combo_row.addWidget(self.theme_combo, stretch=1)
        env_layout.addLayout(combo_row)

        top_grid.addWidget(env_card, 0, 2, 1, 1)
        top_grid.setColumnStretch(0, 1)
        top_grid.setColumnStretch(1, 1)
        top_grid.setColumnStretch(2, 1)
        root.addLayout(top_grid)

        # ---- Stats Strip ----
        stats_row = QHBoxLayout()
        stats_row.setSpacing(10)
        self.pill_mcp = QLabel("MCP: 启动中")
        self.pill_ocr = QLabel("OCR: 未框选")
        self.pill_counts = QLabel("字幕 0 · 高光 0 · 生词 0 · 术语 0")
        for pill in (self.pill_mcp, self.pill_ocr, self.pill_counts):
            pill.setObjectName("StatPill")
            stats_row.addWidget(pill)
        stats_row.addStretch()
        root.addLayout(stats_row)

        # ---- Live Bilingual Transcript Feed ----
        feed_card = QFrame()
        feed_card.setObjectName("Card")
        feed_layout = QVBoxLayout(feed_card)
        feed_layout.setContentsMargins(14, 12, 14, 12)
        feed_layout.setSpacing(8)

        feed_header = QHBoxLayout()
        feed_title = QLabel("实时双语字幕流")
        feed_title.setObjectName("SectionTitle")
        feed_header.addWidget(feed_title)
        feed_header.addStretch()

        self.filter_input = QLineEdit()
        self.filter_input.setPlaceholderText("筛选关键词...")
        self.filter_input.setFixedWidth(210)
        self.filter_input.textChanged.connect(self._render_feed)
        feed_header.addWidget(self.filter_input)

        self.star_btn = self._make_btn("★ 收藏高光", self.overlay.bookmark_latest)
        self.copy_btn = self._make_btn("复制最新", self.overlay._copy_latest)
        self.clear_view_btn = self._make_btn("清空视图", self._clear_view)
        for b in (self.star_btn, self.copy_btn, self.clear_view_btn):
            feed_header.addWidget(b)
        feed_layout.addLayout(feed_header)

        self.feed_browser = QTextBrowser()
        self.feed_browser.setObjectName("FeedBrowser")
        self.feed_browser.setOpenExternalLinks(False)
        feed_layout.addWidget(self.feed_browser, stretch=1)
        root.addWidget(feed_card, stretch=1)

        # ---- Footer ----
        footer = QHBoxLayout()
        self.footer_hint = QLabel("提示：关闭本窗口会最小化到右下角系统托盘，悬浮字幕与 MCP 继续运行；双击托盘图标可随时唤回。")
        self.footer_hint.setObjectName("FooterHint")
        footer.addWidget(self.footer_hint, stretch=1)

        self.hide_btn = self._make_btn("隐藏到托盘", self.hide)
        self.quit_btn = self._make_btn("退出程序", self._quit_completely, danger=True)
        footer.addWidget(self.hide_btn)
        footer.addWidget(self.quit_btn)
        root.addLayout(footer)

    def _make_btn(
        self,
        text: str,
        slot: Callable[[], None],
        *,
        checkable: bool = False,
        primary: bool = False,
        danger: bool = False,
    ) -> QPushButton:
        btn = QPushButton(text)
        btn.setCheckable(checkable)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        if primary:
            btn.setObjectName("PrimaryBtn")
        elif danger:
            btn.setObjectName("DangerBtn")
        btn.clicked.connect(slot)
        return btn

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QWidget {
                background-color: #0B1120;
                color: #E2E8F0;
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                font-size: 13px;
            }
            QLabel#AppTitle {
                font-size: 20px;
                font-weight: 700;
                color: #F8FAFC;
            }
            QLabel#AppSubtitle {
                font-size: 12px;
                color: #94A3B8;
            }
            QFrame#Card {
                background-color: #111827;
                border: 1px solid #1E293B;
                border-radius: 12px;
            }
            QLabel#SectionTitle {
                font-size: 13px;
                font-weight: 600;
                color: #38BDF8;
                background-color: transparent;
            }
            QLabel#MetaText {
                font-size: 12px;
                color: #CBD5E1;
                background-color: transparent;
            }
            QLabel#StatPill {
                background-color: #1E293B;
                color: #CBD5E1;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 4px 10px;
                font-size: 12px;
            }
            QLabel#FooterHint {
                font-size: 11px;
                color: #64748B;
            }
            QProgressBar#ControlAudioMeter {
                background-color: #1E293B;
                border: none;
                border-radius: 4px;
            }
            QProgressBar#ControlAudioMeter::chunk {
                background-color: #38BDF8;
                border-radius: 4px;
            }
            QPushButton {
                background-color: #1E293B;
                color: #E2E8F0;
                border: 1px solid #334155;
                border-radius: 8px;
                padding: 6px 12px;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #273549;
                border-color: #38BDF8;
            }
            QPushButton:checked {
                background-color: #0284C7;
                color: #FFFFFF;
                border-color: #38BDF8;
                font-weight: 600;
            }
            QPushButton#PrimaryBtn {
                background-color: #0284C7;
                color: #FFFFFF;
                border-color: #38BDF8;
                font-weight: 600;
            }
            QPushButton#PrimaryBtn:hover {
                background-color: #0369A1;
            }
            QPushButton#DangerBtn {
                background-color: #3F1D2B;
                color: #FDA4AF;
                border-color: #881337;
            }
            QPushButton#DangerBtn:hover {
                background-color: #881337;
                color: #FFFFFF;
            }
            QComboBox, QLineEdit {
                background-color: #0F172A;
                color: #F1F5F9;
                border: 1px solid #334155;
                border-radius: 7px;
                padding: 5px 8px;
                font-size: 12px;
            }
            QComboBox:hover, QLineEdit:focus {
                border-color: #38BDF8;
            }
            QTextBrowser#FeedBrowser {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 8px;
                padding: 8px;
            }
            """
        )

    # ------------------------------------------------------------------
    # Reactive slots
    # ------------------------------------------------------------------
    def _on_entry(self, entry: TranscriptEntry) -> None:
        self._entries.append(entry)
        self._entries = self._entries[-120:]
        self._render_feed()

    def _on_audio_level(self, level: float) -> None:
        # Amplify quiet comfortable headphone levels gently for clearer visual feedback.
        scaled = min(100, int(round(min(1.0, level * 14.0) * 100)))
        self.audio_meter.setValue(scaled)

    def _on_status(self, snap: dict[str, Any]) -> None:
        for w in (
            self.audio_btn,
            self.ocr_btn,
            self.clip_btn,
            self.tts_btn,
            self.lock_btn,
            self.pause_btn,
            self.preset_combo,
            self.theme_combo,
        ):
            w.blockSignals(True)

        self.audio_btn.setChecked(bool(snap.get("audio_enabled")))
        self.ocr_btn.setChecked(bool(snap.get("ocr_enabled")))
        self.clip_btn.setChecked(bool(snap.get("clipboard_enabled")))
        self.tts_btn.setChecked(bool(snap.get("tts_enabled")))
        self.lock_btn.setChecked(bool(snap.get("click_through")))
        paused = bool(snap.get("paused"))
        self.pause_btn.setChecked(paused)
        self.pause_btn.setText("▶ 继续" if paused else "⏸ 暂停")

        p_idx = self.preset_combo.findData(snap.get("scene_preset", "general"))
        if p_idx >= 0:
            self.preset_combo.setCurrentIndex(p_idx)
        t_idx = self.theme_combo.findData(snap.get("overlay_theme", "dark_glass"))
        if t_idx >= 0:
            self.theme_combo.setCurrentIndex(t_idx)

        for w in (
            self.audio_btn,
            self.ocr_btn,
            self.clip_btn,
            self.tts_btn,
            self.lock_btn,
            self.pause_btn,
            self.preset_combo,
            self.theme_combo,
        ):
            w.blockSignals(False)

        self.audio_status_label.setText(f"音频：{snap.get('audio_status', '就绪')}")
        self.pill_mcp.setText(f"MCP：{snap.get('mcp_status', '未启动')}  |  {snap.get('mcp_url', '')}")
        self.pill_ocr.setText(f"OCR：{snap.get('ocr_status', '未框选')}")
        self.pill_counts.setText(
            f"字幕 {snap.get('history_count', 0)} · 高光 {snap.get('bookmark_count', 0)} · "
            f"生词 {snap.get('vocab_count', 0)} · 术语 {snap.get('glossary_count', 0)}"
        )
        self.overlay_toggle_btn.setText("隐藏悬浮窗" if self.overlay.isVisible() else "显示悬浮窗")

    def _render_feed(self) -> None:
        query = self.filter_input.text().strip().lower()
        badge_colors = {
            "audio": ("语音", "#38BDF8"),
            "ocr": ("画面", "#A78BFA"),
            "clip": ("剪贴板", "#34D399"),
            "mcp": ("反重力", "#FBBF24"),
        }
        items = self._entries
        if query:
            items = [
                e
                for e in items
                if query in (e.original or "").lower() or query in (e.translated or "").lower()
            ]
        if not items:
            self.feed_browser.setHtml(
                "<div style='color:#64748B;padding:24px;text-align:center;'>"
                "暂无字幕记录。播放视频语音、按 Ctrl+Alt+S 框选画面字幕或按 Ctrl+Alt+Q 截图快译即可实时显示。"
                "</div>"
            )
            return

        blocks: list[str] = []
        for e in items[-80:]:
            label, color = badge_colors.get(e.source, (e.source, "#94A3B8"))
            orig_html = (
                f"<div style='color:#94A3B8;font-size:12px;margin-top:3px;'>{html.escape(e.original)}</div>"
                if e.original
                else ""
            )
            blocks.append(
                "<div style='background:#111827;border:1px solid #1E293B;border-radius:8px;"
                "padding:8px 10px;margin-bottom:8px;'>"
                f"<div><span style='color:{color};font-weight:600;font-size:11px;'>[{label}]</span> "
                f"<span style='color:#64748B;font-size:11px;'>{html.escape(e.time_str)}</span></div>"
                f"{orig_html}"
                f"<div style='color:#F8FAFC;font-size:14px;font-weight:600;margin-top:3px;'>{html.escape(e.translated)}</div>"
                "</div>"
            )
        self.feed_browser.setHtml("".join(blocks))
        sb = self.feed_browser.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _toggle_overlay(self) -> None:
        self.overlay.toggle_visibility()
        self.overlay_toggle_btn.setText("隐藏悬浮窗" if self.overlay.isVisible() else "显示悬浮窗")

    def _open_dashboard(self) -> None:
        webbrowser.open(self.config.dashboard_url())

    def _toggle_audio(self) -> None:
        self.state.set_controls(audio_enabled=self.audio_btn.isChecked())
        save_config(self.config, self.config_path)

    def _toggle_ocr(self) -> None:
        enabled = self.ocr_btn.isChecked()
        if enabled and self.state.get_ocr_region() is None:
            self.overlay.open_region_selector()
            return
        self.state.set_controls(ocr_enabled=enabled)
        save_config(self.config, self.config_path)

    def _toggle_clipboard(self) -> None:
        self.overlay.clip_btn.setChecked(self.clip_btn.isChecked())
        self.overlay._toggle_clipboard()

    def _toggle_tts(self) -> None:
        self.state.set_controls(tts_enabled=self.tts_btn.isChecked())
        save_config(self.config, self.config_path)

    def _on_preset_changed(self) -> None:
        preset_key = str(self.preset_combo.currentData())
        self.state.apply_scene_preset(preset_key)
        save_config(self.config, self.config_path)
        self.overlay._apply_styles()

    def _on_theme_changed(self) -> None:
        self.config.overlay_theme = str(self.theme_combo.currentData())
        save_config(self.config, self.config_path)
        self.overlay._apply_styles()

    def _clear_view(self) -> None:
        self._entries.clear()
        self._render_feed()

    def _quit_completely(self) -> None:
        self.overlay._quit_app()

    def closeEvent(self, event: QCloseEvent) -> None:
        event.ignore()
        self.hide()
        tray = getattr(self.overlay, "_tray", None)
        if tray is not None and not self._tray_hint_shown:
            self._tray_hint_shown = True
            tray.showMessage(
                "主控台已隐藏到系统托盘",
                "悬浮字幕与 Antigravity MCP 继续在后台运行，双击托盘图标可随时打开主控台。",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )
