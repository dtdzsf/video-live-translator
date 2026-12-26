"""Screen region capture, pixel-change detection, and real-time RapidOCR worker."""

from __future__ import annotations

import difflib
import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from .config import AppConfig
from .state import AppState, Region
from .translator import TranslationEngine, TranslationError

logger = logging.getLogger(__name__)


def image_to_small_gray(img: Image.Image, max_width: int = 240) -> np.ndarray:
    """Convert a PIL image to a compact grayscale uint8 array for fast diffing."""
    gray = img.convert("L")
    if gray.width > max_width and gray.width > 0:
        ratio = max_width / float(gray.width)
        new_h = max(1, int(round(gray.height * ratio)))
        gray = gray.resize((max_width, new_h), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.uint8)


def compute_frame_diff(prev_gray: Optional[np.ndarray], curr_gray: np.ndarray) -> float:
    """Compute mean absolute pixel difference (0..255) between two grayscale frames."""
    if prev_gray is None or prev_gray.shape != curr_gray.shape:
        return 255.0
    diff = np.abs(prev_gray.astype(np.int16) - curr_gray.astype(np.int16))
    return float(np.mean(diff))


def text_similarity(a: str, b: str) -> float:
    """Compute normalized similarity ratio in [0.0, 1.0] to suppress OCR jitter."""
    na = re.sub(r"\s+", " ", (a or "").strip()).lower()
    nb = re.sub(r"\s+", " ", (b or "").strip()).lower()
    if not na and not nb:
        return 1.0
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def is_meaningful_ocr_text(text: str) -> bool:
    """Return True if OCR extracted meaningful text rather than stray single symbols."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if len(cleaned) < 2:
        return False
    alnum = re.sub(r"[\W_]+", "", cleaned, flags=re.UNICODE)
    return len(alnum) >= 2


class ScreenCaptureService:
    """Thread-safe screen capture wrapper over mss."""

    def capture_image(
        self,
        region: Optional[Region] = None,
        full_screen: bool = False,
    ) -> Image.Image:
        import mss  # type: ignore[import-not-found]

        with mss.mss() as sct:
            if full_screen or region is None:
                monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
            else:
                monitor = {
                    "left": region.left,
                    "top": region.top,
                    "width": region.width,
                    "height": region.height,
                }
            raw = sct.grab(monitor)
            return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

    def capture_to_file(
        self,
        save_path: Path,
        region: Optional[Region] = None,
        full_screen: bool = False,
    ) -> tuple[Path, Image.Image]:
        img = self.capture_image(region=region, full_screen=full_screen)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(save_path, format="PNG")
        return save_path, img


class RapidOCREngine:
    """Lazy-loaded offline RapidOCR (ONNX Runtime) text recognizer."""

    def __init__(self, min_score: float = 0.55) -> None:
        self.min_score = min_score
        self._engine: Any = None
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> Any:
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is None:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

                self._engine = RapidOCR()
        return self._engine

    def extract_text(self, img: Image.Image) -> str:
        """Run OCR on a PIL Image and return reading-order lines joined by spaces."""
        engine = self._ensure_loaded()
        arr = np.asarray(img.convert("RGB"))
        result, _elapse = engine(arr)
        if not result:
            return ""

        items: list[tuple[float, float, str]] = []
        for entry in result:
            try:
                box, text, score = entry[0], str(entry[1]).strip(), float(entry[2])
            except (IndexError, TypeError, ValueError):
                continue
            if not text or score < self.min_score:
                continue
            top_y = min(pt[1] for pt in box)
            left_x = min(pt[0] for pt in box)
            items.append((top_y, left_x, text))

        # Sort roughly top-to-bottom, then left-to-right.
        items.sort(key=lambda it: (round(it[0] / 12.0), it[1]))
        return " ".join(it[2] for it in items).strip()


class ScreenOCRWorker:
    """Continuously monitors a user-selected screen region and translates changed text."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        translator: TranslationEngine,
        capturer: Optional[ScreenCaptureService] = None,
        ocr_engine: Optional[RapidOCREngine] = None,
    ) -> None:
        self.config = config
        self.state = state
        self.translator = translator
        self.capturer = capturer or ScreenCaptureService()
        self.ocr_engine = ocr_engine or RapidOCREngine()

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._last_text: str = ""

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="ScreenOCRWorker",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def reset_diff_state(self) -> None:
        self._prev_gray = None
        self._last_text = ""

    def capture_and_ocr_once(
        self,
        full_screen: bool = False,
        run_ocr: bool = True,
        region_override: Optional[Region] = None,
    ) -> dict[str, Any]:
        """On-demand frame capture (used by Antigravity MCP capture_video_frame and Quick Snapshot)."""
        from .postprocess import clean_subtitle_text

        region = None if full_screen else (region_override or self.state.get_ocr_region())
        ts = time.strftime("%Y%m%d_%H%M%S")
        frame_path = self.state.data_dir / "frames" / f"frame_{ts}.png"
        saved_path, img = self.capturer.capture_to_file(
            frame_path,
            region=region,
            full_screen=full_screen,
        )
        self.state.set_latest_screenshot(str(saved_path))

        ocr_text = ""
        ocr_error = None
        if run_ocr:
            try:
                raw_text = self.ocr_engine.extract_text(img)
                ocr_text = clean_subtitle_text(
                    raw_text,
                    ignore_patterns=self.config.ocr_ignore_patterns,
                    strip_player_noise=True,
                )
            except Exception as exc:
                ocr_error = str(exc)

        return {
            "image_path": str(saved_path),
            "width": img.width,
            "height": img.height,
            "region": region.to_dict() if region and not full_screen else "full_screen",
            "ocr_text": ocr_text,
            "ocr_error": ocr_error,
        }

    def capture_snapshot_and_translate(self, region: Region, pin_seconds: float = 8.0) -> dict[str, Any]:
        """One-shot screenshot OCR + instant translation pinned to the overlay (Ctrl+Alt+Q)."""
        snap = self.capture_and_ocr_once(full_screen=False, run_ocr=True, region_override=region)
        text = snap.get("ocr_text", "")
        translated = ""
        if text:
            try:
                translated = self.translator.translate(text)
            except TranslationError as exc:
                translated = f"[翻译失败: {exc}]"
            self.state.add_entry("ocr", original=text, translated=translated, pin_seconds=pin_seconds)
        snap["translated"] = translated
        return snap

    def _run_loop(self) -> None:
        from .postprocess import clean_subtitle_text

        while not self._stop_event.is_set():
            interval = max(0.25, float(self.config.ocr_interval_seconds))
            region = self.state.get_ocr_region()

            if not self.state.ocr_enabled or self.state.paused:
                self._stop_event.wait(0.25)
                continue

            if region is None:
                self.state.set_component_status(ocr="等待框选区域 (Ctrl+Alt+S)")
                self._stop_event.wait(0.5)
                continue

            try:
                img = self.capturer.capture_image(region=region, full_screen=False)
                curr_gray = image_to_small_gray(img)
                diff = compute_frame_diff(self._prev_gray, curr_gray)
                if diff < self.config.ocr_diff_threshold:
                    self._stop_event.wait(interval)
                    continue
                self._prev_gray = curr_gray

                self.state.set_component_status(
                    ocr=f"监控中 ({region.width}x{region.height})"
                )
                raw_text = self.ocr_engine.extract_text(img)
                text = clean_subtitle_text(
                    raw_text,
                    ignore_patterns=self.config.ocr_ignore_patterns,
                    strip_player_noise=True,
                )
            except Exception as exc:
                logger.warning("Screen OCR loop error: %s", exc)
                self.state.set_component_status(ocr=f"画面识别异常: {exc}")
                self._stop_event.wait(1.5)
                continue

            if not is_meaningful_ocr_text(text):
                self._stop_event.wait(interval)
                continue

            if text_similarity(text, self._last_text) >= self.config.ocr_text_similarity_threshold:
                self._stop_event.wait(interval)
                continue

            self._last_text = text
            try:
                translated = self.translator.translate(text)
            except TranslationError as exc:
                logger.warning("OCR translation error: %s", exc)
                translated = f"[翻译失败: {exc}]"

            if translated:
                self.state.add_entry("ocr", original=text, translated=translated)

            self._stop_event.wait(interval)
