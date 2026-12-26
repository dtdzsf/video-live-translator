"""PySide6 floating translucent subtitle overlay, region selector, study/vocab center, tray & hotkeys."""

from __future__ import annotations

import html
import logging
import threading
import webbrowser
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import QObject, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QAction, QColor, QFont, QGuiApplication, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizeGrip,
    QSpinBox,
    QSystemTrayIcon,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .audio_asr import list_windows_loopback_devices
from .config import AppConfig, save_config
from .exporter import export_session
from .mcp_server import build_antigravity_mcp_config_snippet
from .presets import OVERLAY_THEMES, SCENE_PRESETS
from .screen_ocr import ScreenOCRWorker
from .state import AppState, Region, TranscriptEntry
from .summarizer import summarize_session
from .translator import TranslationEngine, TranslationError

logger = logging.getLogger(__name__)


def _create_tray_icon() -> QIcon:
    """Render a crisp minimal icon dynamically without requiring external .ico assets."""
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(14, 165, 233))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(4, 4, 56, 56, 14, 14)
    p.setPen(QColor(255, 255, 255))
    p.setFont(QFont("Microsoft YaHei UI", 26, QFont.Weight.Bold))
    p.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "译")
    p.end()
    return QIcon(pix)


class UiBridge(QObject):
    """Thread-safe Qt signal bridge from background workers & global hotkeys to UI thread."""

    entry_received = Signal(object)
    status_updated = Signal(dict)
    audio_level_updated = Signal(float)
    hotkey_select_region = Signal()
    hotkey_quick_snapshot = Signal()
    hotkey_toggle_pause = Signal()
    hotkey_toggle_visibility = Signal()
    hotkey_toggle_click_through = Signal()
    hotkey_bookmark = Signal()
    hotkey_open_history = Signal()
    snapshot_done = Signal(dict)
    summary_done = Signal(dict)
    lookup_done = Signal(dict)


class GlobalHotkeyManager:
    """System-wide Windows/macOS hotkeys via pynput."""

    def __init__(self, bridge: UiBridge) -> None:
        self._bridge = bridge
        self._listener: Any = None

    def start(self) -> bool:
        try:
            from pynput import keyboard  # type: ignore[import-not-found]
        except ImportError:
            logger.info("pynput not installed; global hotkeys disabled")
            return False

        try:
            self._listener = keyboard.GlobalHotKeys(
                {
                    "<ctrl>+<alt>+s": self._bridge.hotkey_select_region.emit,
                    "<ctrl>+<alt>+q": self._bridge.hotkey_quick_snapshot.emit,
                    "<ctrl>+<alt>+p": self._bridge.hotkey_toggle_pause.emit,
                    "<ctrl>+<alt>+h": self._bridge.hotkey_toggle_visibility.emit,
                    "<ctrl>+<alt>+t": self._bridge.hotkey_toggle_click_through.emit,
                    "<ctrl>+<alt>+m": self._bridge.hotkey_bookmark.emit,
                    "<ctrl>+<alt>+l": self._bridge.hotkey_open_history.emit,
                }
            )
            self._listener.start()
            return True
        except Exception as exc:
            logger.warning("Failed to start global hotkeys: %s", exc)
            return False

    def stop(self) -> None:
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None


class RegionSelectorOverlay(QWidget):
    """Full-screen translucent rubber-band selector mapping Qt coordinates to physical pixels."""

    region_selected = Signal(object)  # emits Region
    cancelled = Signal()

    def __init__(self, prompt_text: str = "按住鼠标左键框选视频硬字幕或 PPT 区域（按 Esc 取消）") -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self._prompt_text = prompt_text
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setCursor(Qt.CursorShape.CrossCursor)

        virtual_geo = QGuiApplication.primaryScreen().virtualGeometry()
        self.setGeometry(virtual_geo)

        self._origin: Optional[QPoint] = None
        self._current: Optional[QPoint] = None
        self._emitted_region = False

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 95))

        painter.setPen(QColor(255, 255, 255))
        font = QFont("Microsoft YaHei UI", 12, QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.drawText(
            self.rect().adjusted(0, 28, 0, 0),
            Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
            self._prompt_text,
        )

        if self._origin is not None and self._current is not None:
            rect = QRect(self._origin, self._current).normalized()
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(rect, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

            pen = QPen(QColor(56, 189, 248), 2)
            painter.setPen(pen)
            painter.drawRect(rect)

            dim_text = f"{rect.width()} × {rect.height()}"
            painter.setPen(QColor(224, 242, 254))
            painter.drawText(rect.left() + 6, max(20, rect.top() - 8), dim_text)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.close()

    def mouseMoveEvent(self, event: Any) -> None:
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None:
            end_pt = event.position().toPoint()
            rect = QRect(self._origin, end_pt).normalized()
            if rect.width() > 12 and rect.height() > 12:
                global_top_left = self.mapToGlobal(rect.topLeft())
                screen = QGuiApplication.screenAt(global_top_left) or QGuiApplication.primaryScreen()
                dpr = float(screen.devicePixelRatio()) if screen is not None else 1.0
                screen_geo = screen.geometry() if screen is not None else QRect(0, 0, 0, 0)
                phys_left = int(round(screen_geo.x() + (global_top_left.x() - screen_geo.x()) * dpr))
                phys_top = int(round(screen_geo.y() + (global_top_left.y() - screen_geo.y()) * dpr))
                phys_width = int(round(rect.width() * dpr))
                phys_height = int(round(rect.height() * dpr))
                self._emitted_region = True
                self.region_selected.emit(
                    Region(left=phys_left, top=phys_top, width=phys_width, height=phys_height)
                )
            self.close()

    def closeEvent(self, event: Any) -> None:
        if not self._emitted_region:
            self.cancelled.emit()
        super().closeEvent(event)

    def keyPressEvent(self, event: Any) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self.close()


class HistoryAndStudyDialog(QDialog):
    """Combined live History search, Vocabulary Book (Anki), Bookmarks, Summary & Exporter."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        translator: TranslationEngine,
        bridge: UiBridge,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.state = state
        self.translator = translator
        self.bridge = bridge

        self.setWindowTitle("历史字幕 · 生词本 · 高光与导出")
        self.resize(840, 560)
        self._build_ui()

        self.bridge.summary_done.connect(self._on_summary_ready)
        self.bridge.lookup_done.connect(self._on_lookup_ready)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs)

        # ---- Tab 1: Bilingual History & Export ----
        tab_hist = QWidget()
        v_hist = QVBoxLayout(tab_hist)
        search_row = QHBoxLayout()
        self.hist_search = QLineEdit()
        self.hist_search.setPlaceholderText("搜索本场视频的原文或译文...")
        self.hist_search.textChanged.connect(self._refresh_history)
        self.hist_source = QComboBox()
        self.hist_source.addItem("全部来源", "all")
        self.hist_source.addItem("语音听译", "audio")
        self.hist_source.addItem("画面 OCR", "ocr")
        self.hist_source.addItem("反重力推送", "mcp")
        self.hist_source.currentIndexChanged.connect(self._refresh_history)
        refresh_btn = QPushButton("刷新")
        refresh_btn.clicked.connect(self._refresh_history)
        search_row.addWidget(self.hist_search, stretch=1)
        search_row.addWidget(self.hist_source)
        search_row.addWidget(refresh_btn)
        v_hist.addLayout(search_row)

        self.hist_table = QTableWidget(0, 4)
        self.hist_table.setHorizontalHeaderLabels(["时间", "来源", "原文", "译文"])
        self.hist_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.hist_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.hist_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.hist_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        v_hist.addWidget(self.hist_table)

        exp_row = QHBoxLayout()
        btn_srt = QPushButton("导出双语 .SRT 字幕")
        btn_srt.clicked.connect(lambda: self._do_export("srt"))
        btn_md = QPushButton("导出 Markdown 学习笔记")
        btn_md.clicked.connect(lambda: self._do_export("markdown"))
        btn_html = QPushButton("导出交互式 HTML 报告")
        btn_html.clicked.connect(lambda: self._do_export("html"))
        exp_row.addWidget(btn_srt)
        exp_row.addWidget(btn_md)
        exp_row.addWidget(btn_html)
        exp_row.addStretch()
        v_hist.addLayout(exp_row)
        tabs.addTab(tab_hist, "历史字幕 & 导出")

        # ---- Tab 2: Vocabulary Book & Anki ----
        tab_vocab = QWidget()
        v_vocab = QVBoxLayout(tab_vocab)
        lookup_row = QHBoxLayout()
        self.vocab_word_edit = QLineEdit()
        self.vocab_word_edit.setPlaceholderText("输入视频里的生词（自动查音标、释义并保存语境）...")
        self.vocab_lookup_btn = QPushButton("查词并加入生词本")
        self.vocab_lookup_btn.clicked.connect(self._lookup_and_add_word)
        self.vocab_anki_btn = QPushButton("导出 Anki (.tsv)")
        self.vocab_anki_btn.clicked.connect(lambda: self._do_export("anki"))
        lookup_row.addWidget(self.vocab_word_edit, stretch=1)
        lookup_row.addWidget(self.vocab_lookup_btn)
        lookup_row.addWidget(self.vocab_anki_btn)
        v_vocab.addLayout(lookup_row)

        self.vocab_table = QTableWidget(0, 4)
        self.vocab_table.setHorizontalHeaderLabels(["单词", "音标", "释义", "视频例句"])
        self.vocab_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.vocab_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.vocab_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.vocab_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        v_vocab.addWidget(self.vocab_table)

        v_del_row = QHBoxLayout()
        del_word_btn = QPushButton("删除选中单词")
        del_word_btn.clicked.connect(self._delete_selected_vocab)
        v_del_row.addWidget(del_word_btn)
        v_del_row.addStretch()
        v_vocab.addLayout(v_del_row)
        tabs.addTab(tab_vocab, "生词本 (Anki)")

        # ---- Tab 3: Bookmarks & Smart Summary ----
        tab_sum = QWidget()
        v_sum = QVBoxLayout(tab_sum)
        sum_bar = QHBoxLayout()
        sum_bar.addWidget(QLabel("阶段智能摘要（基于当前大模型或离线提取）："))
        sum_bar.addStretch()
        self.sum_btn = QPushButton("生成最近 10 分钟摘要")
        self.sum_btn.clicked.connect(self._run_summary)
        sum_bar.addWidget(self.sum_btn)
        v_sum.addLayout(sum_bar)

        self.summary_edit = QTextEdit()
        self.summary_edit.setReadOnly(True)
        self.summary_edit.setPlaceholderText("点击上方按钮汇总本场视频重点与高频术语...")
        v_sum.addWidget(self.summary_edit, stretch=1)

        v_sum.addWidget(QLabel("已收藏的高光时刻（快捷键 Ctrl+Alt+M）："))
        self.bm_table = QTableWidget(0, 3)
        self.bm_table.setHorizontalHeaderLabels(["时间", "译文", "原文 / 备注"])
        self.bm_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.bm_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.bm_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        v_sum.addWidget(self.bm_table, stretch=1)
        tabs.addTab(tab_sum, "高光收藏 & 摘要")

        self._refresh_history()
        self._refresh_vocab()
        self._refresh_bookmarks()

    def _refresh_history(self) -> None:
        q = self.hist_search.text().strip()
        src = str(self.hist_source.currentData())
        entries = self.state.search_entries(q, source=src, limit=300) if q else self.state.get_recent_entries(300, source=src)
        entries = list(reversed(entries))
        badge = {"audio": "语音", "ocr": "画面", "mcp": "反重力"}
        self.hist_table.setRowCount(len(entries))
        for r, e in enumerate(entries):
            self.hist_table.setItem(r, 0, QTableWidgetItem(e.time_str))
            self.hist_table.setItem(r, 1, QTableWidgetItem(badge.get(e.source, e.source)))
            self.hist_table.setItem(r, 2, QTableWidgetItem(e.original))
            self.hist_table.setItem(r, 3, QTableWidgetItem(e.translated))

    def _refresh_vocab(self) -> None:
        items = self.state.vocab.list_entries(limit=300)
        self.vocab_table.setRowCount(len(items))
        for r, v in enumerate(items):
            self.vocab_table.setItem(r, 0, QTableWidgetItem(v.word))
            self.vocab_table.setItem(r, 1, QTableWidgetItem(v.phonetic))
            self.vocab_table.setItem(r, 2, QTableWidgetItem(v.meaning))
            self.vocab_table.setItem(r, 3, QTableWidgetItem(v.context_sentence))

    def _refresh_bookmarks(self) -> None:
        items = self.state.list_bookmarks(limit=100)
        self.bm_table.setRowCount(len(items))
        for r, b in enumerate(items):
            self.bm_table.setItem(r, 0, QTableWidgetItem(b.time_str))
            self.bm_table.setItem(r, 1, QTableWidgetItem(b.translated))
            extra = f"{b.original}  ({b.note})" if b.note else b.original
            self.bm_table.setItem(r, 2, QTableWidgetItem(extra))

    def _lookup_and_add_word(self) -> None:
        word = self.vocab_word_edit.text().strip()
        if not word:
            return
        self.vocab_lookup_btn.setEnabled(False)
        recent = self.state.get_recent_entries(1)
        ctx_orig = recent[-1].original if recent else ""
        ctx_trans = recent[-1].translated if recent else ""

        def _worker() -> None:
            try:
                res = self.translator.lookup_word(
                    word,
                    context_sentence=ctx_orig,
                    context_translation=ctx_trans,
                    save_to_vocab=True,
                )
            except Exception as exc:
                res = {"error": str(exc)}
            self.bridge.lookup_done.emit(res)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_lookup_ready(self, res: dict[str, Any]) -> None:
        self.vocab_lookup_btn.setEnabled(True)
        if "error" in res:
            QMessageBox.warning(self, "查词失败", res["error"])
            return
        self.vocab_word_edit.clear()
        self._refresh_vocab()

    def _delete_selected_vocab(self) -> None:
        row = self.vocab_table.currentRow()
        if row < 0:
            return
        item = self.vocab_table.item(row, 0)
        if item is not None:
            self.state.vocab.remove(item.text())
            self._refresh_vocab()

    def _run_summary(self) -> None:
        self.sum_btn.setEnabled(False)
        self.summary_edit.setPlainText("正在生成最近 10 分钟视频摘要...")

        def _worker() -> None:
            res = summarize_session(self.config, self.state, self.translator, minutes=10.0)
            self.bridge.summary_done.emit(res)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_summary_ready(self, res: dict[str, Any]) -> None:
        self.sum_btn.setEnabled(True)
        self.summary_edit.setPlainText(res.get("summary", ""))

    def _do_export(self, fmt: str) -> None:
        try:
            out_path = export_session(
                self.state,
                fmt=fmt,
                summary_text=self.summary_edit.toPlainText().strip(),
            )
            QMessageBox.information(self, "导出成功", f"已导出到：\n{out_path}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))


class SettingsDialog(QDialog):
    """Settings dialog for Translation backend, Audio/OCR/TTS, Overlay theme, Web Dashboard & MCP."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        translator: TranslationEngine,
        config_path: Path,
        on_saved: Callable[[], None],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.state = state
        self.translator = translator
        self.config_path = config_path
        self._on_saved = on_saved

        self.setWindowTitle("实时视频翻译 - 设置 & 反重力 MCP")
        self.resize(680, 540)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        tabs = QTabWidget()
        root.addWidget(tabs)

        # ---- Tab 1: Translation Engine ----
        tab_trans = QWidget()
        form_trans = QFormLayout(tab_trans)

        self.provider_combo = QComboBox()
        self.provider_combo.addItem("免费翻译（免配置开箱即用）", "free")
        self.provider_combo.addItem("Google Gemini API（语境更准）", "gemini")
        self.provider_combo.addItem("OpenAI 兼容 API（OpenAI / DeepSeek / Ollama）", "openai_compat")
        idx = self.provider_combo.findData(self.config.translator_provider)
        self.provider_combo.setCurrentIndex(max(0, idx))

        self.source_lang_edit = QLineEdit(self.config.source_lang)
        self.target_lang_edit = QLineEdit(self.config.target_lang)
        self.skip_target_check = QCheckBox("识别内容已是目标语言时自动跳过翻译（省延迟与配额）")
        self.skip_target_check.setChecked(self.config.skip_target_language)

        self.gemini_key_edit = QLineEdit(self.config.gemini_api_key)
        self.gemini_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.gemini_key_edit.setPlaceholderText("留空则读取环境变量 GEMINI_API_KEY")
        self.gemini_model_edit = QLineEdit(self.config.gemini_model)

        self.openai_url_edit = QLineEdit(self.config.openai_base_url)
        self.openai_key_edit = QLineEdit(self.config.openai_api_key)
        self.openai_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.openai_key_edit.setPlaceholderText("本地 Ollama 可留空；否则填 API Key")
        self.openai_model_edit = QLineEdit(self.config.openai_model)

        test_btn = QPushButton("测试翻译连接")
        test_btn.clicked.connect(self._test_translation)

        form_trans.addRow("翻译引擎:", self.provider_combo)
        form_trans.addRow("源语言 (auto/en/ja):", self.source_lang_edit)
        form_trans.addRow("目标语言 (zh-CN/en):", self.target_lang_edit)
        form_trans.addRow("", self.skip_target_check)
        form_trans.addRow("Gemini API Key:", self.gemini_key_edit)
        form_trans.addRow("Gemini 模型:", self.gemini_model_edit)
        form_trans.addRow("OpenAI 兼容 Base URL:", self.openai_url_edit)
        form_trans.addRow("OpenAI 兼容 Key:", self.openai_key_edit)
        form_trans.addRow("OpenAI 兼容模型:", self.openai_model_edit)
        form_trans.addRow("", test_btn)
        tabs.addTab(tab_trans, "翻译引擎")

        # ---- Tab 2: Audio ASR, OCR, TTS & Appearance ----
        tab_cap = QWidget()
        form_cap = QFormLayout(tab_cap)

        self.whisper_model_combo = QComboBox()
        for m in ("tiny", "base", "small", "medium", "large-v3-turbo"):
            self.whisper_model_combo.addItem(m, m)
        self.whisper_model_combo.setCurrentText(self.config.whisper_model)

        self.whisper_device_combo = QComboBox()
        for d in ("auto", "cuda", "cpu"):
            self.whisper_device_combo.addItem(d, d)
        self.whisper_device_combo.setCurrentText(self.config.whisper_device)

        self.audio_device_combo = QComboBox()
        self.audio_device_combo.addItem("自动跟随 Windows 默认播放设备 (推荐)", None)
        for dev in list_windows_loopback_devices():
            self.audio_device_combo.addItem(f"[{dev['index']}] {dev['name']}", dev["index"])
        if self.config.audio_device_index is not None:
            d_idx = self.audio_device_combo.findData(self.config.audio_device_index)
            if d_idx >= 0:
                self.audio_device_combo.setCurrentIndex(d_idx)

        self.ocr_interval_spin = QDoubleSpinBox()
        self.ocr_interval_spin.setRange(0.25, 5.0)
        self.ocr_interval_spin.setSingleStep(0.1)
        self.ocr_interval_spin.setValue(self.config.ocr_interval_seconds)

        self.ocr_ignore_edit = QLineEdit(", ".join(self.config.ocr_ignore_patterns))
        self.ocr_ignore_edit.setPlaceholderText("英文逗号分隔要过滤的水印或正则，如 Bilibili, 试看版")

        self.theme_combo = QComboBox()
        for key, theme in OVERLAY_THEMES.items():
            self.theme_combo.addItem(theme["name"], key)
        t_idx = self.theme_combo.findData(self.config.overlay_theme)
        self.theme_combo.setCurrentIndex(max(0, t_idx))

        self.max_lines_spin = QSpinBox()
        self.max_lines_spin.setRange(1, 3)
        self.max_lines_spin.setValue(self.config.overlay_max_lines)

        self.font_size_spin = QSpinBox()
        self.font_size_spin.setRange(12, 36)
        self.font_size_spin.setValue(self.config.overlay_font_size)

        self.tts_rate_spin = QSpinBox()
        self.tts_rate_spin.setRange(-10, 10)
        self.tts_rate_spin.setValue(self.config.tts_rate)

        self.show_orig_check = QCheckBox("悬浮窗同时显示原文")
        self.show_orig_check.setChecked(self.config.overlay_show_original)

        form_cap.addRow("Whisper 语音模型:", self.whisper_model_combo)
        form_cap.addRow("Whisper 运行设备:", self.whisper_device_combo)
        form_cap.addRow("Windows 音频回环设备:", self.audio_device_combo)
        form_cap.addRow("画面 OCR 检测间隔 (秒):", self.ocr_interval_spin)
        form_cap.addRow("OCR 过滤水印/词:", self.ocr_ignore_edit)
        form_cap.addRow("悬浮字幕主题:", self.theme_combo)
        form_cap.addRow("悬浮窗滚动行数 (1~3):", self.max_lines_spin)
        form_cap.addRow("悬浮字幕字号:", self.font_size_spin)
        form_cap.addRow("Windows 朗读语速 (-10~10):", self.tts_rate_spin)
        form_cap.addRow("", self.show_orig_check)
        tabs.addTab(tab_cap, "识别 & 外观 & 朗读")

        # ---- Tab 3: Antigravity MCP & Web Dashboard ----
        tab_mcp = QWidget()
        v_mcp = QVBoxLayout(tab_mcp)
        self.lan_check = QCheckBox("允许局域网手机/平板访问 Web 伴看仪表盘（需重启生效，绑定 0.0.0.0）")
        self.lan_check.setChecked(self.config.allow_lan_dashboard)
        v_mcp.addWidget(self.lan_check)

        lan_info = self.config.dashboard_url(prefer_lan=True)
        v_mcp.addWidget(
            QLabel(
                f"<b>Antigravity MCP (Streamable HTTP):</b> <code>{self.config.mcp_endpoint_url()}</code><br>"
                f"<b>本机 / 局域网 Web 伴看台:</b> <code>{lan_info}</code><br>"
                "将下方 JSON 合并到 <code>%USERPROFILE%\\.gemini\\config\\mcp_config.json</code>，"
                "并在 Antigravity 权限策略中放行 <code>mcp(video-translator/*)</code>。"
            )
        )
        self.mcp_snippet_edit = QTextEdit()
        self.mcp_snippet_edit.setReadOnly(True)
        self.mcp_snippet_edit.setPlainText(build_antigravity_mcp_config_snippet(self.config))
        v_mcp.addWidget(self.mcp_snippet_edit)

        btn_row = QHBoxLayout()
        install_mcp_btn = QPushButton("一键写入 Antigravity 配置 & 安装 Skill")
        install_mcp_btn.clicked.connect(self._auto_install_mcp)
        copy_json_btn = QPushButton("复制 JSON")
        copy_json_btn.clicked.connect(self._copy_mcp_json)
        copy_cli_btn = QPushButton("复制 agy 命令")
        copy_cli_btn.clicked.connect(self._copy_cli_cmd)
        btn_row.addWidget(install_mcp_btn)
        btn_row.addWidget(copy_json_btn)
        btn_row.addWidget(copy_cli_btn)
        v_mcp.addLayout(btn_row)

        btn_row2 = QHBoxLayout()
        open_dash_btn = QPushButton("打开 Web 伴看台")
        open_dash_btn.clicked.connect(lambda: webbrowser.open(self.config.dashboard_url()))
        doctor_btn = QPushButton("运行环境体检")
        doctor_btn.clicked.connect(self._run_doctor)
        shortcut_btn = QPushButton("创建桌面快捷方式")
        shortcut_btn.clicked.connect(self._create_shortcut)
        btn_row2.addWidget(open_dash_btn)
        btn_row2.addWidget(doctor_btn)
        btn_row2.addWidget(shortcut_btn)
        v_mcp.addLayout(btn_row2)
        tabs.addTab(tab_mcp, "反重力 MCP & 伴看台")

        # ---- Tab 4: Glossary ----
        tab_gloss = QWidget()
        v_gloss = QVBoxLayout(tab_gloss)
        v_gloss.addWidget(QLabel("术语表与反重力 MCP / Web 伴看台实时双向同步，支持一键导入行业包："))
        pack_row = QHBoxLayout()
        for pkey, plabel in (
            ("ai_llm", "+ AI / 大模型"),
            ("software_dev", "+ 软件架构"),
            ("finance_econ", "+ 金融经济"),
            ("gaming_acg", "+ 游戏动漫"),
        ):
            pbtn = QPushButton(plabel)
            pbtn.clicked.connect(lambda _checked=False, k=pkey: self._import_glossary_pack(k))
            pack_row.addWidget(pbtn)
        v_gloss.addLayout(pack_row)

        self.gloss_table = QTableWidget(0, 2)
        self.gloss_table.setHorizontalHeaderLabels(["原文术语", "指定译文"])
        self.gloss_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        v_gloss.addWidget(self.gloss_table)

        add_row = QHBoxLayout()
        self.term_edit = QLineEdit()
        self.term_edit.setPlaceholderText("原文术语，例如 RAG")
        self.trans_edit = QLineEdit()
        self.trans_edit.setPlaceholderText("指定译文，例如 检索增强生成")
        add_btn = QPushButton("添加/更新")
        add_btn.clicked.connect(self._add_glossary_term)
        del_btn = QPushButton("删除选中")
        del_btn.clicked.connect(self._delete_glossary_term)
        add_row.addWidget(self.term_edit)
        add_row.addWidget(self.trans_edit)
        add_row.addWidget(add_btn)
        add_row.addWidget(del_btn)
        v_gloss.addLayout(add_row)
        self._refresh_glossary_table()
        tabs.addTab(tab_gloss, "专业术语表")

        # ---- Footer ----
        footer = QHBoxLayout()
        footer.addStretch()
        save_btn = QPushButton("保存并生效")
        save_btn.clicked.connect(self._save)
        cancel_btn = QPushButton("关闭")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(save_btn)
        footer.addWidget(cancel_btn)
        root.addLayout(footer)

    def _auto_install_mcp(self) -> None:
        from .win_utils import install_antigravity_mcp_and_skill

        try:
            res = install_antigravity_mcp_and_skill(self.config)
            msg = (
                f"已自动写入 Antigravity MCP 配置：\n{res['mcp_config_path']}\n\n"
                f"Skill 安装位置：\n{res.get('skill_installed_path') or '未找到内置模板'}\n\n"
                "提示：在 Antigravity 中重启或重载 MCP，并放行 mcp(video-translator/*) 权限即可免弹窗联动。"
            )
            QMessageBox.information(self, "配置成功", msg)
        except Exception as exc:
            QMessageBox.warning(self, "配置失败", str(exc))

    def _run_doctor(self) -> None:
        from .win_utils import format_doctor_report, run_environment_doctor

        report = run_environment_doctor(self.config)
        QMessageBox.information(self, "环境体检报告", format_doctor_report(report))

    def _create_shortcut(self) -> None:
        from .win_utils import create_windows_desktop_shortcut

        res = create_windows_desktop_shortcut(self.config_path.parent)
        if res.get("ok"):
            QMessageBox.information(self, "创建成功", f"桌面快捷方式已创建：\n{res['shortcut_path']}")
        else:
            QMessageBox.warning(self, "无法创建", str(res.get("error", "未知错误")))

    def _import_glossary_pack(self, pack_key: str) -> None:
        info = self.state.merge_glossary_pack(pack_key)
        self.translator.clear_cache()
        self._refresh_glossary_table()
        QMessageBox.information(
            self,
            "导入成功",
            f"已导入「{info['name']}」术语包（新增 {info['added']} 条，当前共 {info['total_terms']} 条）。",
        )

    def _refresh_glossary_table(self) -> None:
        gloss = self.state.get_glossary()
        self.gloss_table.setRowCount(len(gloss))
        for row, (term, trans) in enumerate(sorted(gloss.items())):
            self.gloss_table.setItem(row, 0, QTableWidgetItem(term))
            self.gloss_table.setItem(row, 1, QTableWidgetItem(trans))

    def _add_glossary_term(self) -> None:
        term = self.term_edit.text().strip()
        trans = self.trans_edit.text().strip()
        if not term or not trans:
            return
        self.state.set_glossary_term(term, trans)
        self.translator.clear_cache()
        self.term_edit.clear()
        self.trans_edit.clear()
        self._refresh_glossary_table()

    def _delete_glossary_term(self) -> None:
        row = self.gloss_table.currentRow()
        if row < 0:
            return
        item = self.gloss_table.item(row, 0)
        if item is not None:
            self.state.remove_glossary_term(item.text())
            self.translator.clear_cache()
            self._refresh_glossary_table()

    def _copy_mcp_json(self) -> None:
        QApplication.clipboard().setText(self.mcp_snippet_edit.toPlainText())
        QMessageBox.information(self, "已复制", "已复制 mcp_config.json 配置片段到剪贴板。")

    def _copy_cli_cmd(self) -> None:
        cmd = f"agy mcp add video-translator {self.config.mcp_endpoint_url()}"
        QApplication.clipboard().setText(cmd)
        QMessageBox.information(self, "已复制", f"已复制命令：\n{cmd}")

    def _apply_form_to_config(self) -> None:
        self.config.translator_provider = str(self.provider_combo.currentData())
        self.config.source_lang = self.source_lang_edit.text().strip() or "auto"
        self.config.target_lang = self.target_lang_edit.text().strip() or "zh-CN"
        self.config.skip_target_language = self.skip_target_check.isChecked()
        self.config.gemini_api_key = self.gemini_key_edit.text().strip()
        self.config.gemini_model = self.gemini_model_edit.text().strip() or "gemini-2.5-flash"
        self.config.openai_base_url = self.openai_url_edit.text().strip() or "https://api.openai.com/v1"
        self.config.openai_api_key = self.openai_key_edit.text().strip()
        self.config.openai_model = self.openai_model_edit.text().strip() or "gpt-4o-mini"
        self.config.whisper_model = self.whisper_model_combo.currentText()
        self.config.whisper_device = self.whisper_device_combo.currentText()
        self.config.audio_device_index = self.audio_device_combo.currentData()
        self.config.ocr_interval_seconds = float(self.ocr_interval_spin.value())
        self.config.ocr_ignore_patterns = [
            p.strip() for p in self.ocr_ignore_edit.text().split(",") if p.strip()
        ]
        self.config.overlay_theme = str(self.theme_combo.currentData())
        self.config.overlay_max_lines = int(self.max_lines_spin.value())
        self.config.overlay_font_size = int(self.font_size_spin.value())
        self.config.tts_rate = int(self.tts_rate_spin.value())
        self.config.overlay_show_original = self.show_orig_check.isChecked()
        self.config.allow_lan_dashboard = self.lan_check.isChecked()

    def _test_translation(self) -> None:
        self._apply_form_to_config()
        self.translator.clear_cache()
        try:
            out = self.translator.translate("Hello, real-time video translation is ready!")
            QMessageBox.information(self, "测试成功", f"翻译结果：\n{out}")
        except TranslationError as exc:
            QMessageBox.warning(self, "测试失败", str(exc))

    def _save(self) -> None:
        self._apply_form_to_config()
        save_config(self.config, self.config_path)
        self.translator.clear_cache()
        self._on_saved()
        self.accept()


class SubtitleOverlay(QWidget):
    """Frameless translucent always-on-top subtitle bar with themes, click-through, tray & quick tools."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        translator: TranslationEngine,
        ocr_worker: ScreenOCRWorker,
        config_path: Path,
        on_quit: Callable[[], None],
        on_region_changed: Callable[[], None],
        on_open_control_center: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool,
        )
        self.config = config
        self.state = state
        self.translator = translator
        self.ocr_worker = ocr_worker
        self.config_path = config_path
        self._on_quit = on_quit
        self._on_region_changed = on_region_changed
        self._on_open_control_center = on_open_control_center

        self._drag_offset: Optional[QPoint] = None
        self._selector: Optional[RegionSelectorOverlay] = None
        self._display_entries: list[TranscriptEntry] = []
        self._tray: Optional[QSystemTrayIcon] = None

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.resize(config.overlay_width, config.overlay_height)
        self._position_bottom_center()
        self._build_ui()
        self._setup_tray()

        self.bridge = UiBridge()
        self.bridge.entry_received.connect(self._handle_entry)
        self.bridge.status_updated.connect(self._handle_status)
        self.bridge.audio_level_updated.connect(self._handle_audio_level)
        self.bridge.hotkey_select_region.connect(self.open_region_selector)
        self.bridge.hotkey_quick_snapshot.connect(self.open_quick_snapshot_selector)
        self.bridge.hotkey_toggle_pause.connect(self.toggle_pause)
        self.bridge.hotkey_toggle_visibility.connect(self.toggle_visibility)
        self.bridge.hotkey_toggle_click_through.connect(self.toggle_click_through)
        self.bridge.hotkey_bookmark.connect(self.bookmark_latest)
        self.bridge.hotkey_open_history.connect(self.open_history_dialog)
        self.bridge.snapshot_done.connect(self._on_snapshot_finished)

        from .clipboard_watch import ClipboardTranslator

        self._clipboard_translator = ClipboardTranslator(state=self.state, translator=self.translator)
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            self._clipboard_translator.seed_current(clipboard.text() or "")
            clipboard.dataChanged.connect(self._on_clipboard_changed)

        self.state.subscribe_entries(self.bridge.entry_received.emit)
        self.state.subscribe_status(self.bridge.status_updated.emit)
        self.state.subscribe_audio_level(self.bridge.audio_level_updated.emit)
        self._handle_status(self.state.get_status_snapshot())
        if config.overlay_click_through:
            self._apply_click_through(True)

    def _position_bottom_center(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + geo.height() - self.height() - 48
        self.move(x, y)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.card = QWidget()
        self.card.setObjectName("SubtitleCard")
        outer.addWidget(self.card)

        layout = QVBoxLayout(self.card)
        layout.setContentsMargins(14, 7, 14, 9)
        layout.setSpacing(4)

        # ---- Top compact toolbar ----
        toolbar = QHBoxLayout()
        toolbar.setSpacing(5)

        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("StatusPill")
        toolbar.addWidget(self.status_label)
        toolbar.addStretch()

        self.preset_combo = QComboBox()
        self.preset_combo.setObjectName("PresetCombo")
        for key, preset in SCENE_PRESETS.items():
            self.preset_combo.addItem(preset.name.split(" / ")[0], key)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        toolbar.addWidget(self.preset_combo)

        self.audio_btn = self._make_btn("语音", self._toggle_audio, checkable=True)
        self.ocr_btn = self._make_btn("画面", self._toggle_ocr, checkable=True)
        self.clip_btn = self._make_btn("剪贴板", self._toggle_clipboard, checkable=True)
        self.clip_btn.setToolTip("开启后复制任意外文自动浮窗翻译")
        self.tts_btn = self._make_btn("朗读", self._toggle_tts, checkable=True)
        self.region_btn = self._make_btn("框选", self.open_region_selector)
        self.snap_btn = self._make_btn("快译", self.open_quick_snapshot_selector)
        self.star_btn = self._make_btn("★", self.bookmark_latest)
        self.star_btn.setToolTip("收藏高光 (Ctrl+Alt+M)")
        self.lock_btn = self._make_btn("穿透", self.toggle_click_through, checkable=True)
        self.lock_btn.setToolTip("鼠标穿透锁定 (Ctrl+Alt+T 解锁)")
        self.pause_btn = self._make_btn("暂停", self.toggle_pause, checkable=True)
        self.history_btn = self._make_btn("历史", self.open_history_dialog)
        self.dash_btn = self._make_btn("伴看台", self._open_web_dashboard)
        self.panel_btn = self._make_btn("主控台", self._open_control_center)
        self.settings_btn = self._make_btn("设置", self._open_settings)
        self.close_btn = self._make_btn("×", self._quit_app)
        self.close_btn.setFixedWidth(24)

        for btn in (
            self.audio_btn,
            self.ocr_btn,
            self.clip_btn,
            self.tts_btn,
            self.region_btn,
            self.snap_btn,
            self.star_btn,
            self.lock_btn,
            self.pause_btn,
            self.history_btn,
            self.dash_btn,
            self.panel_btn,
            self.settings_btn,
            self.close_btn,
        ):
            toolbar.addWidget(btn)
        layout.addLayout(toolbar)

        # ---- Thin live audio activity pulse bar ----
        self.audio_meter = QProgressBar()
        self.audio_meter.setRange(0, 100)
        self.audio_meter.setValue(0)
        self.audio_meter.setTextVisible(False)
        self.audio_meter.setFixedHeight(3)
        self.audio_meter.setObjectName("AudioMeter")
        layout.addWidget(self.audio_meter)

        # ---- Multi-line rolling bilingual subtitle display ----
        bottom_row = QHBoxLayout()
        self.subtitle_label = QLabel(
            "<div style='color:#CBD5E1;font-size:13px;'>等待视频语音或画面字幕 · Ctrl+Alt+S 框选持续OCR · Ctrl+Alt+Q 一键截图快译</div>"
            "<div style='color:#FFFFFF;font-size:18px;font-weight:600;margin-top:2px;'>实时翻译已就绪 · 手机/副屏可打开 Web 伴看台或连接 Antigravity MCP</div>"
        )
        self.subtitle_label.setObjectName("SubtitleDisplay")
        self.subtitle_label.setTextFormat(Qt.TextFormat.RichText)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        bottom_row.addWidget(self.subtitle_label, stretch=1)

        grip = QSizeGrip(self.card)
        grip.setFixedSize(14, 14)
        bottom_row.addWidget(grip, alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        layout.addLayout(bottom_row)

        self._apply_styles()

    def _setup_tray(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self._tray = QSystemTrayIcon(_create_tray_icon(), self)
        self._tray.setToolTip("实时视频翻译 + Antigravity MCP")
        menu = QMenu()

        actions = [
            ("打开桌面主控台", self._open_control_center),
            ("显示 / 隐藏悬浮窗 (Ctrl+Alt+H)", self.toggle_visibility),
            ("切换鼠标穿透锁定 (Ctrl+Alt+T)", self.toggle_click_through),
            ("框选持续 OCR 字幕区 (Ctrl+Alt+S)", self.open_region_selector),
            ("一键截图快译 (Ctrl+Alt+Q)", self.open_quick_snapshot_selector),
            ("收藏当前高光 (Ctrl+Alt+M)", self.bookmark_latest),
            ("历史字幕 / 生词本 / 导出 (Ctrl+Alt+L)", self.open_history_dialog),
            ("打开 Web 伴看仪表盘", self._open_web_dashboard),
            ("设置 & 反重力 MCP", self._open_settings),
            ("退出程序", self._quit_app),
        ]
        for label, cb in actions:
            act = QAction(label, self)
            act.triggered.connect(cb)
            menu.addAction(act)

        self._tray.setContextMenu(menu)
        self._tray.activated.connect(
            lambda reason: self._open_control_center()
            if reason == QSystemTrayIcon.ActivationReason.DoubleClick
            else None
        )
        self._tray.show()

    def _make_btn(
        self,
        text: str,
        slot: Callable[[], None],
        checkable: bool = False,
    ) -> QPushButton:
        btn = QPushButton(text)
        btn.setCheckable(checkable)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(slot)
        return btn

    def _apply_styles(self) -> None:
        theme = OVERLAY_THEMES.get(self.config.overlay_theme, OVERLAY_THEMES["dark_glass"])
        alpha = max(80, min(245, int(self.config.overlay_opacity * 255)))
        alpha_low = max(55, int(alpha * 0.52))
        card_bg = theme["card_bg"].format(alpha=alpha, alpha_low=alpha_low)
        self.setStyleSheet(
            f"""
            QWidget#SubtitleCard {{
                background-color: {card_bg};
                border: 1px solid {theme['border']};
                border-radius: 12px;
            }}
            QLabel#StatusPill {{
                color: {theme['accent']};
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                font-size: 11px;
            }}
            QProgressBar#AudioMeter {{
                background-color: rgba(255, 255, 255, 16);
                border: none;
                border-radius: 1px;
            }}
            QProgressBar#AudioMeter::chunk {{
                background-color: {theme['accent']};
                border-radius: 1px;
            }}
            QComboBox#PresetCombo {{
                background-color: rgba(255, 255, 255, 20);
                color: #E2E8F0;
                border: 1px solid rgba(255, 255, 255, 28);
                border-radius: 6px;
                padding: 1px 6px;
                font-size: 11px;
            }}
            QPushButton {{
                background-color: rgba(255, 255, 255, 22);
                color: #E2E8F0;
                border: 1px solid rgba(255, 255, 255, 30);
                border-radius: 6px;
                padding: 2px 7px;
                font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
                font-size: 11px;
            }}
            QPushButton:hover {{
                background-color: rgba(56, 189, 248, 70);
            }}
            QPushButton:checked {{
                background-color: rgba(14, 165, 233, 155);
                color: #FFFFFF;
                border-color: rgba(125, 211, 252, 190);
            }}
            """
        )
        self._render_subtitles()

    def _render_subtitles(self) -> None:
        if not self._display_entries:
            return
        theme = OVERLAY_THEMES.get(self.config.overlay_theme, OVERLAY_THEMES["dark_glass"])
        trans_px = max(12, int(self.config.overlay_font_size))
        orig_px = max(10, trans_px - 5)
        max_lines = max(1, min(3, int(self.config.overlay_max_lines)))
        visible = self._display_entries[-max_lines:]
        badge_map = {"audio": "[语音]", "ocr": "[画面]", "mcp": "[反重力]", "clip": "[剪贴板]"}

        blocks: list[str] = []
        for idx, entry in enumerate(visible):
            is_latest = idx == len(visible) - 1
            badge = badge_map.get(entry.source, "")
            t_color = theme["trans_color"] if is_latest else "#94A3B8"
            t_size = trans_px if is_latest else max(12, trans_px - 3)
            parts: list[str] = []
            if self.config.overlay_show_original and entry.original:
                parts.append(
                    f"<div style='color:{theme['orig_color']};font-size:{orig_px}px;opacity:{'1' if is_latest else '0.75'};'>"
                    f"{html.escape(badge)} {html.escape(entry.original)}</div>"
                )
            elif is_latest:
                parts.append(
                    f"<div style='color:{theme['accent']};font-size:{orig_px}px;'>{html.escape(badge)} {html.escape(entry.time_str)}</div>"
                )
            parts.append(
                f"<div style='color:{t_color};font-size:{t_size}px;font-weight:{'600' if is_latest else '400'};'>"
                f"{html.escape(entry.translated)}</div>"
            )
            blocks.append("".join(parts))

        self.subtitle_label.setText("<div style='margin-bottom:4px;'>" + "</div><div style='margin-top:4px;'>".join(blocks) + "</div>")

    # ------------------------------------------------------------------
    # Reactive handlers
    # ------------------------------------------------------------------
    def _handle_entry(self, entry: TranscriptEntry) -> None:
        if entry.source not in ("mcp", "clip") and self.state.is_overlay_pinned():
            return
        self._display_entries.append(entry)
        self._display_entries = self._display_entries[-5:]
        self._render_subtitles()

    def _handle_audio_level(self, level: float) -> None:
        self.audio_meter.setValue(int(round(max(0.0, min(1.0, level)) * 100)))

    def _handle_status(self, snapshot: dict[str, Any]) -> None:
        for widget in (
            self.audio_btn,
            self.ocr_btn,
            self.clip_btn,
            self.tts_btn,
            self.pause_btn,
            self.lock_btn,
            self.preset_combo,
        ):
            widget.blockSignals(True)
        self.audio_btn.setChecked(bool(snapshot["audio_enabled"]))
        self.ocr_btn.setChecked(bool(snapshot["ocr_enabled"]))
        self.clip_btn.setChecked(bool(snapshot.get("clipboard_enabled", False)))
        self.tts_btn.setChecked(bool(snapshot["tts_enabled"]))
        self.pause_btn.setChecked(bool(snapshot["paused"]))
        self.pause_btn.setText("继续" if snapshot["paused"] else "暂停")
        self.lock_btn.setChecked(bool(snapshot["click_through"]))
        p_idx = self.preset_combo.findData(snapshot.get("scene_preset", "general"))
        if p_idx >= 0:
            self.preset_combo.setCurrentIndex(p_idx)
        for widget in (
            self.audio_btn,
            self.ocr_btn,
            self.clip_btn,
            self.tts_btn,
            self.pause_btn,
            self.lock_btn,
            self.preset_combo,
        ):
            widget.blockSignals(False)

        self._apply_click_through(bool(snapshot["click_through"]))
        parts = [
            f"语音:{'开' if snapshot['audio_enabled'] else '关'}",
            f"画面:{'开' if snapshot['ocr_enabled'] else '关'}",
            f"MCP:{snapshot['mcp_status']}",
        ]
        if snapshot["click_through"]:
            parts.insert(0, "穿透中(Ctrl+Alt+T解锁)")
        if snapshot["paused"]:
            parts.insert(0, "已暂停")
        self.status_label.setText(" | ".join(parts))

    def _apply_click_through(self, enabled: bool) -> None:
        currently = bool(self.windowFlags() & Qt.WindowType.WindowTransparentForInput)
        if currently == enabled:
            return
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, enabled)
        if was_visible:
            self.show()

    # ------------------------------------------------------------------
    # User actions & hotkeys
    # ------------------------------------------------------------------
    def _on_preset_changed(self) -> None:
        preset_key = str(self.preset_combo.currentData())
        self.state.apply_scene_preset(preset_key)
        save_config(self.config, self.config_path)
        self._apply_styles()

    def _toggle_audio(self) -> None:
        self.state.set_controls(audio_enabled=self.audio_btn.isChecked())
        save_config(self.config, self.config_path)

    def _toggle_ocr(self) -> None:
        enabled = self.ocr_btn.isChecked()
        if enabled and self.state.get_ocr_region() is None:
            self.open_region_selector()
            return
        self.state.set_controls(ocr_enabled=enabled)
        save_config(self.config, self.config_path)

    def _toggle_clipboard(self) -> None:
        enabled = self.clip_btn.isChecked()
        if enabled:
            clipboard = QApplication.clipboard()
            if clipboard is not None:
                self._clipboard_translator.seed_current(clipboard.text() or "")
        self.state.set_controls(clipboard_enabled=enabled)
        save_config(self.config, self.config_path)

    def _on_clipboard_changed(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        text = clipboard.text() or ""
        if text:
            self._clipboard_translator.handle_text_async(text)

    def _toggle_tts(self) -> None:
        self.state.set_controls(tts_enabled=self.tts_btn.isChecked())
        save_config(self.config, self.config_path)

    def toggle_pause(self) -> None:
        self.state.toggle_pause()

    def toggle_click_through(self) -> None:
        locked = self.state.toggle_click_through()
        save_config(self.config, self.config_path)
        if self._tray is not None and locked:
            self._tray.showMessage(
                "已开启鼠标穿透",
                "字幕不再拦截视频/游戏点击；按 Ctrl+Alt+T 或右键托盘图标可解除锁定。",
                QSystemTrayIcon.MessageIcon.Information,
                2500,
            )

    def toggle_visibility(self) -> None:
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()

    def bookmark_latest(self) -> None:
        bm = self.state.add_bookmark()
        self.status_label.setText(f"★ 已收藏高光 #{bm.id} ({bm.time_str})")

    def open_region_selector(self) -> None:
        self.hide()
        self._selector = RegionSelectorOverlay("按住鼠标左键框选持续监控的字幕区域（按 Esc 取消）")
        self._selector.region_selected.connect(self._on_region_picked)
        self._selector.cancelled.connect(self.show)
        self._selector.show()
        self._selector.activateWindow()

    def _on_region_picked(self, region: Region) -> None:
        self.state.set_ocr_region(region, auto_enable=True)
        save_config(self.config, self.config_path)
        self._on_region_changed()
        self.show()
        self.raise_()
        self.status_label.setText(f"已锁定持续 OCR 区域 {region.width}×{region.height}")

    def open_quick_snapshot_selector(self) -> None:
        self.hide()
        self._selector = RegionSelectorOverlay("按住鼠标左键框选要立即翻译的画面/PPT/代码（按 Esc 取消）")
        self._selector.region_selected.connect(self._on_quick_snapshot_picked)
        self._selector.cancelled.connect(self.show)
        self._selector.show()
        self._selector.activateWindow()

    def _on_quick_snapshot_picked(self, region: Region) -> None:
        self.show()
        self.raise_()
        self.status_label.setText("正在识别并翻译截图...")

        def _worker() -> None:
            try:
                res = self.ocr_worker.capture_snapshot_and_translate(region, pin_seconds=8.0)
            except Exception as exc:
                res = {"ocr_error": str(exc)}
            self.bridge.snapshot_done.emit(res)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_snapshot_finished(self, res: dict[str, Any]) -> None:
        if res.get("ocr_error"):
            self.status_label.setText(f"截图识别失败: {res['ocr_error']}")
        elif not res.get("ocr_text"):
            self.status_label.setText("截图区域未识别到文字")
        else:
            self.status_label.setText("截图快译完成（已置顶保护 8 秒）")

    def open_history_dialog(self) -> None:
        dlg = HistoryAndStudyDialog(
            config=self.config,
            state=self.state,
            translator=self.translator,
            bridge=self.bridge,
            parent=self,
        )
        dlg.exec()

    def _open_web_dashboard(self) -> None:
        webbrowser.open(self.config.dashboard_url())

    def _open_control_center(self) -> None:
        if self._on_open_control_center is not None:
            self._on_open_control_center()
        else:
            self.toggle_visibility()

    def _open_settings(self) -> None:
        dlg = SettingsDialog(
            config=self.config,
            state=self.state,
            translator=self.translator,
            config_path=self.config_path,
            on_saved=self._apply_styles,
            parent=self,
        )
        dlg.exec()

    def _quit_app(self) -> None:
        if self._tray is not None:
            self._tray.hide()
        self._on_quit()
        QApplication.quit()

    # ------------------------------------------------------------------
    # Mouse drag & context menu for frameless window
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        elif event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())

    def mouseMoveEvent(self, event: Any) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)

    def mouseReleaseEvent(self, _event: Any) -> None:
        self._drag_offset = None

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        act_copy = menu.addAction("复制最新双语字幕")
        act_copy.triggered.connect(self._copy_latest)
        act_bm = menu.addAction("★ 收藏高光 (Ctrl+Alt+M)")
        act_bm.triggered.connect(self.bookmark_latest)
        act_snap = menu.addAction("一键截图快译 (Ctrl+Alt+Q)")
        act_snap.triggered.connect(self.open_quick_snapshot_selector)
        act_hist = menu.addAction("历史字幕 / 生词本 / 导出 (Ctrl+Alt+L)")
        act_hist.triggered.connect(self.open_history_dialog)
        act_lock = menu.addAction("开启鼠标穿透锁定 (Ctrl+Alt+T)")
        act_lock.triggered.connect(self.toggle_click_through)
        menu.exec(global_pos)

    def _copy_latest(self) -> None:
        if not self._display_entries:
            return
        latest = self._display_entries[-1]
        text = f"{latest.original}\n{latest.translated}" if latest.original else latest.translated
        QApplication.clipboard().setText(text)
        self.status_label.setText("已复制最新字幕到剪贴板")
