"""Zero-dependency Windows native SAPI TTS speaker for optional translated audio dubbing."""

from __future__ import annotations

import logging
import queue
import subprocess
import sys
import threading
from typing import Callable, Optional

from .config import AppConfig
from .state import AppState, TranscriptEntry

logger = logging.getLogger(__name__)

_PS_TTS_SCRIPT = r"""
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = __RATE__
$synth.Volume = __VOLUME__
while (($line = [Console]::In.ReadLine()) -ne $null) {
    if ($line -eq "__EXIT__") { break }
    if (-not [string]::IsNullOrWhiteSpace($line)) {
        $synth.Speak($line)
    }
}
"""


class WindowsTTSSpeaker:
    """Speaks incoming translated subtitles aloud using Windows SAPI with stale-line dropping."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        speak_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config
        self.state = state
        self._custom_speak_fn = speak_fn

        self._queue: queue.Queue[str] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.state.subscribe_entries(self._on_entry)
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="WindowsTTSSpeaker",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.state.unsubscribe_entries(self._on_entry)
        self._close_process()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _on_entry(self, entry: TranscriptEntry) -> None:
        if not self.state.tts_enabled or self.state.paused:
            return
        text = (entry.translated or "").strip()
        if not text or text.startswith("[翻译失败"):
            return
        # Always keep only the latest subtitle so voice dubbing never falls behind the video.
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            pass

    def _ensure_ps_process(self) -> Optional[subprocess.Popen[str]]:
        if sys.platform != "win32":
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        rate = max(-10, min(10, int(self.config.tts_rate)))
        vol = max(0, min(100, int(self.config.tts_volume)))
        script = _PS_TTS_SCRIPT.replace("__RATE__", str(rate)).replace("__VOLUME__", str(vol))

        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=creationflags,
            )
            return self._proc
        except Exception as exc:
            logger.warning("Failed to start Windows SAPI TTS process: %s", exc)
            return None

    def _close_process(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.write("__EXIT__\n")
                proc.stdin.flush()
                proc.stdin.close()
            proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue

            if not self.state.tts_enabled or self.state.paused:
                continue

            clean_line = " ".join(text.splitlines()).strip()
            if not clean_line:
                continue

            if self._custom_speak_fn is not None:
                try:
                    self._custom_speak_fn(clean_line)
                except Exception:
                    pass
                continue

            proc = self._ensure_ps_process()
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.write(clean_line + "\n")
                    proc.stdin.flush()
                except Exception:
                    self._close_process()
