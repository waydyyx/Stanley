"""Synthèse vocale locale avec Piper (voix française hors-ligne) + lecture."""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from ..config import PIPER_DIR

logger = logging.getLogger("stanley.audio.tts")

_SENTENCE_RE = re.compile(r"[^.!?…\n]+[.!?…\n]*", re.MULTILINE)


def split_sentences(text: str, max_chars: int = 280) -> list[str]:
    """Découpe le texte en phrases courtes pour permettre l'interruption."""
    text = re.sub(r"[*_#`]+", "", text or "").strip()
    if not text:
        return []
    parts = [m.group(0).strip() for m in _SENTENCE_RE.finditer(text)]
    chunks: list[str] = []
    for part in parts:
        while len(part) > max_chars:
            cut = part.rfind(" ", 0, max_chars)
            cut = cut if cut > 40 else max_chars
            chunks.append(part[:cut].strip())
            part = part[cut:].strip()
        if part:
            chunks.append(part)
    return chunks


def audio_envelope(audio: np.ndarray, rate: int, frame_s: float = 0.04) -> list[float]:
    """Calcule une enveloppe RMS normalisée (0..1) par fenêtres de ``frame_s`` secondes."""
    if rate <= 0:
        return []
    mono = np.asarray(audio, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return []
    hop = max(1, int(rate * frame_s))
    values: list[float] = []
    for start in range(0, mono.size, hop):
        frame = mono[start : start + hop].astype(np.float64)
        values.append(float(np.sqrt(np.mean(np.square(frame)))))
    peak = max(values) if values else 0.0
    if peak <= 1e-9:
        return [0.0 for _ in values]
    return [float(np.clip(value / peak, 0.0, 1.0)) for value in values]


class PiperTTS:
    def __init__(
        self,
        voice_name: str = "fr_FR-siwis-medium",
        piper_dir: Path | str | None = None,
        output_device: int | None = None,
        enabled: bool = True,
        volume: float = 1.0,
    ) -> None:
        self.voice_name = voice_name
        self.piper_dir = Path(piper_dir) if piper_dir else PIPER_DIR
        self.model_path = self.piper_dir / (voice_name if voice_name.endswith(".onnx") else f"{voice_name}.onnx")
        self.output_device = output_device
        self.enabled = enabled
        self.volume = volume
        self._voice = None
        self._lock = threading.Lock()
        self._speak_lock = threading.Lock()
        self._stop = threading.Event()
        self._speaking = threading.Event()

    @property
    def available(self) -> bool:
        return self.enabled and self.model_path.exists()

    @property
    def speaking(self) -> bool:
        return self._speaking.is_set()

    def _load(self):
        if self._voice is None:
            if not self.model_path.exists():
                raise FileNotFoundError(f"Voix Piper introuvable : {self.model_path}")
            from piper import PiperVoice

            self._voice = PiperVoice.load(self.model_path)
        return self._voice

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Retourne (audio float32 mono, fréquence d'échantillonnage)."""
        with self._lock:
            voice = self._load()
            audio_parts: list[np.ndarray] = []
            rate = 22050
            for chunk in voice.synthesize(text):
                rate = int(chunk.sample_rate)
                audio_parts.append(np.asarray(chunk.audio_float_array, dtype=np.float32).reshape(-1))
        if not audio_parts:
            return np.zeros(0, dtype=np.float32), rate
        return np.concatenate(audio_parts), rate

    def stop(self) -> None:
        """Demande l'arrêt de la lecture en cours."""
        self._stop.set()
        if self._speaking.is_set():
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:  # noqa: BLE001
                pass

    def speak(
        self,
        text: str,
        should_stop: Callable[[], bool] | None = None,
        on_level: Callable[[float], None] | None = None,
    ) -> float:
        """Synthétise et joue le texte par phrases. Retourne la durée de parole (s).

        ``on_level`` reçoit périodiquement l'enveloppe réelle du son joué (0..1).
        """
        if not self.available:
            return 0.0
        chunks = split_sentences(text)
        if not chunks:
            return 0.0
        import sounddevice as sd

        def emit(value: float) -> None:
            if on_level is None:
                return
            try:
                on_level(float(value))
            except Exception:  # noqa: BLE001
                pass

        # Sérialise PortAudio : deux appels concurrents à sd.play() corrompent le tas natif sous Windows.
        self.stop()
        with self._speak_lock:
            self._stop.clear()
            started = time.perf_counter()
            played_s = 0.0
            self._speaking.set()
            try:
                for sentence in chunks:
                    if self._stop.is_set() or (should_stop is not None and should_stop()):
                        break
                    try:
                        audio, rate = self.synthesize(sentence)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Synthèse Piper échouée : %s", exc)
                        break
                    if audio.size == 0:
                        continue
                    if self.volume != 1.0:
                        audio = np.clip(audio * self.volume, -1.0, 1.0)
                    envelope = audio_envelope(audio, rate)
                    frame_s = 0.04
                    done = threading.Event()

                    def _wait_audio() -> None:
                        try:
                            sd.wait()
                        except Exception:  # noqa: BLE001
                            pass
                        finally:
                            done.set()

                    try:
                        sd.play(audio, samplerate=rate, device=self.output_device)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Lecture audio échouée : %s", exc)
                        break
                    waiter = threading.Thread(target=_wait_audio, daemon=True, name="stanley-tts-wait")
                    waiter.start()
                    audio_started = time.perf_counter()
                    last_emit = -frame_s
                    stop_requested = False
                    while not done.wait(0.01):
                        if self._stop.is_set() or (should_stop is not None and should_stop()):
                            stop_requested = True
                            try:
                                sd.stop()
                            except Exception:  # noqa: BLE001
                                pass
                            break
                        if on_level is not None:
                            elapsed = time.perf_counter() - audio_started
                            if elapsed - last_emit >= frame_s:
                                last_emit = elapsed
                                idx = int(elapsed / frame_s)
                                emit(envelope[idx] if 0 <= idx < len(envelope) else 0.0)
                    waiter.join(timeout=0.5)
                    emit(0.0)
                    played_s += time.perf_counter() - started
                    if stop_requested or self._stop.is_set() or (should_stop is not None and should_stop()):
                        break
            finally:
                self._speaking.clear()
                self._stop.clear()
            return played_s
