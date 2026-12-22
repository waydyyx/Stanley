"""Transcription locale de la parole avec faster-whisper (FR).

Le modèle est chargé paresseusement au premier usage. Sur cette machine
(RTX 3080), CUDA est tenté puis on retombe proprement sur le CPU (int8).
Aucun audio n'est envoyé à l'extérieur.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import WHISPER_DIR

logger = logging.getLogger("stanley.audio.stt")


@dataclass
class STTResult:
    text: str
    latency_ms: float
    model: str
    device: str
    duration_s: float = 0.0


class WhisperSTT:
    def __init__(
        self,
        model_name: str = "small",
        device: str = "auto",
        model_dir: Path | str | None = None,
        compute_type: str = "int8",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.model_dir = Path(model_dir) if model_dir else WHISPER_DIR / model_name
        self.compute_type = compute_type
        self._model = None
        self._active_device: str | None = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def active_device(self) -> str:
        return self._active_device or self.device

    def _candidates(self) -> list[tuple[str, str]]:
        if self.device == "auto":
            return [("cuda", "float16"), ("cpu", "int8")]
        if self.device == "cuda":
            return [("cuda", "float16"), ("cpu", "int8")]
        return [("cpu", self.compute_type)]

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from faster_whisper import WhisperModel

            last_error: Exception | None = None
            for device, compute_type in self._candidates():
                try:
                    kwargs = {}
                    if self.model_dir.exists():
                        kwargs["download_root"] = str(self.model_dir.parent)
                    model = WhisperModel(
                        self.model_name,
                        device=device,
                        compute_type=compute_type,
                        local_files_only=False,
                        **kwargs,
                    )
                    # Une mini-transcription force l'initialisation réelle du backend.
                    list(model.transcribe(np.zeros(1600, dtype=np.float32), language="fr")[0])
                    self._model = model
                    self._active_device = device
                    logger.info("Whisper '%s' chargé (%s, %s)", self.model_name, device, compute_type)
                    return
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    logger.warning("Whisper indisponible sur %s : %s", device, exc)
            raise RuntimeError(f"Impossible de charger faster-whisper : {last_error}")

    def transcribe(self, audio_16k: np.ndarray, *, language: str = "fr") -> STTResult:
        """Transcrit un signal mono float32 à 16 kHz."""
        self.load()
        audio = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        duration = audio.size / 16000.0
        t0 = time.perf_counter()
        with self._lock:
            segments, _info = self._model.transcribe(
                audio,
                language=language,
                beam_size=5,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                condition_on_previous_text=False,
                temperature=0.0,
            )
            text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return STTResult(
            text=text,
            latency_ms=latency_ms,
            model=self.model_name,
            device=self.active_device,
            duration_s=duration,
        )
