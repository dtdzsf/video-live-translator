"""Windows WASAPI loopback audio capture + real-time faster-whisper ASR worker."""

from __future__ import annotations

import logging
import os
import queue
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .config import AppConfig
from .state import AppState
from .translator import TranslationEngine, TranslationError

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000

# Common Whisper hallucinations on music / background noise segments.
_HALLUCINATION_EXACT = {
    "thank you.",
    "thank you",
    "thanks for watching.",
    "thanks for watching!",
    "thanks for watching",
    "please subscribe",
    "subscribe",
    "you",
    "bye.",
    "bye",
    "thank you for watching.",
    "thank you for watching",
    "谢谢观看",
    "谢谢大家",
    "感谢观看",
    "请订阅",
    "ご視聴ありがとうございました",
    "字幕",
}


_CUDA_DLL_HANDLES: list[Any] = []


def register_windows_cuda_dlls() -> list[str]:
    """Add pip-installed nvidia/*/bin directories to Windows DLL search path for ctranslate2."""
    if sys.platform != "win32":
        return []
    added: list[str] = []
    seen: set[str] = set()
    candidates: list[Path] = []
    for base in sys.path:
        if not base:
            continue
        nv_root = Path(base) / "nvidia"
        if nv_root.is_dir():
            for bin_dir in nv_root.glob("*/bin"):
                if bin_dir.is_dir():
                    candidates.append(bin_dir.resolve())
    for bin_dir in candidates:
        s = str(bin_dir)
        if s in seen:
            continue
        seen.add(s)
        try:
            if hasattr(os, "add_dll_directory"):
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(s))
        except OSError:
            pass
        if s not in os.environ.get("PATH", ""):
            os.environ["PATH"] = s + os.pathsep + os.environ.get("PATH", "")
        added.append(s)
    return added


def pcm16_to_mono_16k(
    raw_bytes: bytes,
    sample_rate: int,
    channels: int,
    target_rate: int = TARGET_SAMPLE_RATE,
) -> np.ndarray:
    """Convert raw 16-bit signed PCM audio bytes into mono float32 samples at 16 kHz."""
    if not raw_bytes or sample_rate <= 0 or channels <= 0:
        return np.zeros(0, dtype=np.float32)

    samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (samples.size // channels) * channels
        if usable == 0:
            return np.zeros(0, dtype=np.float32)
        mat = samples[:usable].reshape(-1, channels)
        if channels > 2:
            # Virtual surround devices (e.g. SteelSeries Sonar 7.1 8ch) often carry
            # stereo audio on 2 channels while the remaining 6 are silent; average
            # only active channels so volume is not diluted by silent surround tracks.
            ch_rms = np.sqrt(np.mean(np.square(mat, dtype=np.float64), axis=0))
            active = ch_rms > 1e-4
            if np.any(active):
                samples = mat[:, active].mean(axis=1)
            else:
                samples = mat.mean(axis=1)
        else:
            samples = mat.mean(axis=1)

    if sample_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)

    new_length = max(1, int(round(samples.size * target_rate / sample_rate)))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_length, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def normalize_for_asr(samples: np.ndarray, target_peak: float = 0.7, max_gain: float = 25.0) -> np.ndarray:
    """Apply bounded peak normalization so quiet Windows system volumes transcribe cleanly."""
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak < 1e-4 or peak >= target_peak:
        return samples
    gain = min(max_gain, target_peak / peak)
    return np.clip(samples * gain, -1.0, 1.0).astype(np.float32)


def compute_rms(samples: np.ndarray) -> float:
    """Return Root Mean Square amplitude in [0.0, 1.0]."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def is_hallucination(text: str) -> bool:
    """Filter empty, punctuation-only, or known Whisper silence-hallucination strings."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return True
    if cleaned.lower() in _HALLUCINATION_EXACT:
        return True
    # Reject punctuation/symbol-only strings.
    alnum = re.sub(r"[\W_]+", "", cleaned, flags=re.UNICODE)
    if len(alnum) < 2:
        return True
    return False


class VadSegmenter:
    """Energy-based Voice Activity Detector that slices continuous audio into sentences."""

    def __init__(
        self,
        sample_rate: int = TARGET_SAMPLE_RATE,
        rms_threshold: float = 0.012,
        silence_seconds: float = 0.65,
        max_chunk_seconds: float = 4.5,
        min_speech_seconds: float = 0.35,
        pre_roll_seconds: float = 0.25,
    ) -> None:
        self.sample_rate = sample_rate
        self.rms_threshold = rms_threshold
        self.silence_samples = int(silence_seconds * sample_rate)
        self.max_chunk_samples = int(max_chunk_seconds * sample_rate)
        self.min_speech_samples = int(min_speech_seconds * sample_rate)
        self.pre_roll_samples = int(pre_roll_seconds * sample_rate)

        self._pre_roll: deque[np.ndarray] = deque()
        self._pre_roll_len = 0
        self._speech_chunks: list[np.ndarray] = []
        self._speech_len = 0
        self._trailing_silence = 0
        self._in_speech = False

    def feed(self, frame: np.ndarray) -> list[np.ndarray]:
        """Ingest a 16 kHz mono float32 frame and return any completed utterance segments."""
        if frame.size == 0:
            return []

        segments: list[np.ndarray] = []
        rms = compute_rms(frame)
        is_voice = rms >= self.rms_threshold

        if not self._in_speech:
            if is_voice:
                self._in_speech = True
                self._trailing_silence = 0
                if self._pre_roll:
                    self._speech_chunks.extend(self._pre_roll)
                    self._speech_len += self._pre_roll_len
                    self._pre_roll.clear()
                    self._pre_roll_len = 0
                self._speech_chunks.append(frame)
                self._speech_len += frame.size
            else:
                self._push_pre_roll(frame)
            return segments

        # Currently inside an active speech utterance.
        self._speech_chunks.append(frame)
        self._speech_len += frame.size

        if is_voice:
            self._trailing_silence = 0
        else:
            self._trailing_silence += frame.size

        hit_silence_end = self._trailing_silence >= self.silence_samples
        hit_max_len = self._speech_len >= self.max_chunk_samples
        if hit_silence_end or hit_max_len:
            seg = self._emit_current()
            if seg is not None:
                segments.append(seg)
        return segments

    def flush(self) -> Optional[np.ndarray]:
        """Flush buffered audio when stopping capture."""
        return self._emit_current()

    def reset(self) -> None:
        self._pre_roll.clear()
        self._pre_roll_len = 0
        self._speech_chunks.clear()
        self._speech_len = 0
        self._trailing_silence = 0
        self._in_speech = False

    def _push_pre_roll(self, frame: np.ndarray) -> None:
        self._pre_roll.append(frame)
        self._pre_roll_len += frame.size
        while self._pre_roll_len > self.pre_roll_samples and len(self._pre_roll) > 1:
            removed = self._pre_roll.popleft()
            self._pre_roll_len -= removed.size

    def _emit_current(self) -> Optional[np.ndarray]:
        if not self._speech_chunks:
            self._in_speech = False
            self._trailing_silence = 0
            return None
        audio = np.concatenate(self._speech_chunks)
        voiced_samples = max(0, audio.size - self._trailing_silence)
        self._speech_chunks.clear()
        self._speech_len = 0
        self._trailing_silence = 0
        self._in_speech = False
        if voiced_samples < self.min_speech_samples:
            return None
        return audio


def list_windows_loopback_devices() -> list[dict[str, Any]]:
    """List available Windows WASAPI loopback playback devices."""
    if sys.platform != "win32":
        return []
    try:
        import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]
    except ImportError:
        return []

    devices: list[dict[str, Any]] = []
    pa = pyaudio.PyAudio()
    try:
        for dev in pa.get_loopback_device_info_generator():
            devices.append(
                {
                    "index": int(dev["index"]),
                    "name": str(dev["name"]),
                    "sample_rate": int(dev["defaultSampleRate"]),
                    "channels": int(dev["maxInputChannels"]),
                }
            )
    except Exception as exc:
        logger.warning("Failed to list WASAPI loopback devices: %s", exc)
    finally:
        pa.terminate()
    return devices


class WindowsLoopbackAudioWorker:
    """Captures Windows system output via WASAPI loopback and transcribes with faster-whisper."""

    def __init__(
        self,
        config: AppConfig,
        state: AppState,
        translator: TranslationEngine,
    ) -> None:
        self.config = config
        self.state = state
        self.translator = translator

        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._asr_thread: Optional[threading.Thread] = None
        self._segment_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=6)
        self._whisper_model: Any = None
        self._last_text: str = ""

    def start(self) -> None:
        if self._capture_thread is not None and self._capture_thread.is_alive():
            return
        self._stop_event.clear()
        self._asr_thread = threading.Thread(
            target=self._asr_loop,
            name="AudioASRWorker",
            daemon=True,
        )
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="WASAPICaptureWorker",
            daemon=True,
        )
        self._asr_thread.start()
        self._capture_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)
        if self._asr_thread is not None:
            self._asr_thread.join(timeout=2.0)

    def _load_whisper(self) -> Any:
        if self._whisper_model is not None:
            return self._whisper_model

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        register_windows_cuda_dlls()
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]

        device = self.config.whisper_device
        compute_type = self.config.whisper_compute_type

        if device == "auto":
            device = "cpu"
            try:
                import ctranslate2  # type: ignore[import-not-found]

                if ctranslate2.get_cuda_device_count() > 0:
                    device = "cuda"
            except Exception:
                device = "cpu"

        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"

        models_dir = self.config.resolved_data_dir() / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        self.state.set_component_status(
            audio=f"正在加载 Whisper ({self.config.whisper_model} / {device})..."
        )
        logger.info(
            "Loading faster-whisper model=%s device=%s compute_type=%s download_root=%s",
            self.config.whisper_model,
            device,
            compute_type,
            models_dir,
        )
        self._whisper_model = WhisperModel(
            self.config.whisper_model,
            device=device,
            compute_type=compute_type,
            download_root=str(models_dir),
        )
        return self._whisper_model

    def _select_loopback_device(self, pa: Any, pyaudio_mod: Any) -> dict[str, Any]:
        if self.config.audio_device_index is not None:
            return pa.get_device_info_by_index(int(self.config.audio_device_index))

        wasapi_info = pa.get_host_api_info_by_type(pyaudio_mod.paWASAPI)
        default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
        if default_speakers.get("isLoopbackDevice"):
            return default_speakers

        for loopback in pa.get_loopback_device_info_generator():
            if default_speakers["name"] in loopback["name"]:
                return loopback

        # Fallback to first available loopback device.
        for loopback in pa.get_loopback_device_info_generator():
            return loopback

        raise RuntimeError("未找到可用的 Windows WASAPI 回环输出设备")

    def _capture_loop(self) -> None:
        if sys.platform != "win32":
            self.state.set_component_status(audio="仅 Windows 支持 WASAPI 系统回环录音")
            return

        try:
            import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]
        except ImportError:
            self.state.set_component_status(audio="缺少 pyaudiowpatch，请先安装依赖")
            return

        segmenter = VadSegmenter(
            sample_rate=TARGET_SAMPLE_RATE,
            rms_threshold=self.config.vad_rms_threshold,
            silence_seconds=self.config.vad_silence_seconds,
            max_chunk_seconds=self.config.vad_max_chunk_seconds,
            min_speech_seconds=self.config.vad_min_speech_seconds,
        )

        pa = pyaudio.PyAudio()
        stream = None
        try:
            device = self._select_loopback_device(pa, pyaudio)
            sample_rate = int(device["defaultSampleRate"])
            channels = max(1, int(device["maxInputChannels"]))
            frames_per_buffer = max(512, int(sample_rate * 0.1))  # 100ms chunks

            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=sample_rate,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=int(device["index"]),
            )
            self.state.set_component_status(audio=f"监听中 ({device['name']})")

            while not self._stop_event.is_set():
                if not self.state.audio_enabled or self.state.paused:
                    segmenter.reset()
                    self.state.update_audio_level(0.0)
                    time.sleep(0.15)
                    continue

                # Sync dynamic preset / settings changes live without restarting audio stream.
                segmenter.rms_threshold = float(self.config.vad_rms_threshold)
                segmenter.silence_samples = int(self.config.vad_silence_seconds * TARGET_SAMPLE_RATE)
                segmenter.max_chunk_samples = int(self.config.vad_max_chunk_seconds * TARGET_SAMPLE_RATE)

                raw = stream.read(frames_per_buffer, exception_on_overflow=False)
                mono_16k = pcm16_to_mono_16k(raw, sample_rate, channels)
                self.state.update_audio_level(compute_rms(mono_16k))
                for utterance in segmenter.feed(mono_16k):
                    self._enqueue_segment(utterance)
        except Exception as exc:
            logger.exception("Audio loopback capture error")
            self.state.set_component_status(audio=f"音频捕获异常: {exc}")
        finally:
            self.state.update_audio_level(0.0)
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()

    def _enqueue_segment(self, utterance: np.ndarray) -> None:
        if self._segment_queue.full():
            try:
                self._segment_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._segment_queue.put_nowait(utterance)
        except queue.Full:
            pass

    def _asr_loop(self) -> None:
        from .postprocess import clean_subtitle_text

        while not self._stop_event.is_set():
            try:
                audio = self._segment_queue.get(timeout=0.3)
            except queue.Empty:
                continue

            if not self.state.audio_enabled or self.state.paused:
                continue

            try:
                model = self._load_whisper()
            except Exception as exc:
                logger.exception("Whisper load error")
                self.state.set_component_status(audio=f"Whisper 加载失败: {exc}")
                time.sleep(2.0)
                continue

            try:
                src_lang = None if self.config.source_lang in ("", "auto") else self.config.source_lang
                asr_audio = normalize_for_asr(audio)
                segments, _info = model.transcribe(
                    asr_audio,
                    language=src_lang,
                    beam_size=1,
                    vad_filter=True,
                    condition_on_previous_text=False,
                )
                raw_text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
                text = clean_subtitle_text(raw_text, strip_player_noise=False)
            except Exception as exc:
                logger.warning("Whisper transcribe error: %s", exc)
                continue

            if is_hallucination(text) or text == self._last_text:
                continue
            self._last_text = text

            try:
                translated = self.translator.translate(text)
            except TranslationError as exc:
                logger.warning("Audio translation error: %s", exc)
                translated = f"[翻译失败: {exc}]"

            if translated:
                self.state.add_entry("audio", original=text, translated=translated)
