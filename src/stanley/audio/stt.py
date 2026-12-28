"""Transcription locale de la parole avec faster-whisper (FR).

Le modèle est chargé paresseusement au premier usage. Sur cette machine
(RTX 3080), CUDA est tenté puis on retombe proprement sur le CPU (int8).
Aucun audio n'est envoyé à l'extérieur.
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import WHISPER_DIR

logger = logging.getLogger("stanley.audio.stt")

# Langue forcée : Stanley répond et comprend en français.
FORCED_LANGUAGE = "fr"
BEAM_SIZE = 5
STT_MODEL_CHOICES = ("small", "medium", "large-v3-turbo")
PROJECT_VOCABULARY = (
    "Stanley, Dylan, scène 3D, cube, sphère, cylindre, cône, tore, plan, "
    "LAB, AR CAM, AR SCREEN, Blender, modèle procédural, ancrage, hiérarchie, "
    "forêt, arbres, planter, placer, à côté, devant, derrière, regrouper, décorer, plusieurs, "
    "suivi caméra, mode suivi, caméra motorisée, suis-moi, arrête le suivi"
)


def gpu_available() -> bool:
    """Indique si CTranslate2 voit un GPU CUDA utilisable (DLL cuBLAS présente sous Windows)."""
    try:
        import ctranslate2

        if int(ctranslate2.get_cuda_device_count()) <= 0:
            return False
        if os.name == "nt":
            ctypes.WinDLL("cublas64_12.dll")
        return True
    except Exception:  # noqa: BLE001
        return False


def recommended_stt_model(has_gpu: bool | None = None) -> str:
    """Modèle conseillé selon la présence d'un GPU."""
    if has_gpu is None:
        has_gpu = gpu_available()
    return "large-v3-turbo" if has_gpu else "small"


def resolve_stt_model(model_name: str | None, has_gpu: bool | None = None) -> str:
    """Résout « auto » ; un modèle explicite reste prioritaire."""
    name = str(model_name or "auto").strip().lower()
    if name in ("", "auto"):
        return recommended_stt_model(has_gpu)
    return name


def stt_model_choices(has_gpu: bool | None = None) -> list[dict[str, object]]:
    """Choix proposés à l'interface, avec recommandation selon le matériel."""
    if has_gpu is None:
        has_gpu = gpu_available()
    recommended = recommended_stt_model(has_gpu)
    return [
        {"value": name, "recommended": name == recommended}
        for name in STT_MODEL_CHOICES
    ]


def stt_model_available(model_name: str, model_dir: Path | str | None = None) -> bool:
    """Vérifie qu'un modèle est déjà présent localement (aucun téléchargement)."""
    path = Path(model_dir) if model_dir else WHISPER_DIR / model_name
    return (path / "model.bin").is_file() and (path / "config.json").is_file()


@dataclass
class STTResult:
    text: str
    latency_ms: float
    model: str
    device: str
    duration_s: float = 0.0
    language: str = FORCED_LANGUAGE
    confidence: float = 1.0
    uncertain: bool = False
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class WhisperSTT:
    def __init__(
        self,
        model_name: str = "small",
        device: str = "auto",
        model_dir: Path | str | None = None,
        compute_type: str = "int8",
        initial_prompt: str = PROJECT_VOCABULARY,
        prompt_provider: Callable[[], str] | None = None,
    ) -> None:
        self.model_name = resolve_stt_model(model_name, gpu_available())
        self.initial_prompt = initial_prompt
        self._prompt_provider = prompt_provider
        self.device = device
        self.model_dir = Path(model_dir) if model_dir else WHISPER_DIR / self.model_name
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
            return [("cuda", "float16"), ("cpu", "int8")] if gpu_available() else [("cpu", "int8")]
        if self.device == "cuda":
            return [("cuda", "float16"), ("cpu", "int8")]
        return [("cpu", self.compute_type)]

    def load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not stt_model_available(self.model_name, self.model_dir):
                raise RuntimeError(
                    f"Modele Whisper indisponible localement : {self.model_name} "
                    f"({self.model_dir}). Telechargement automatique refuse."
                )
            from faster_whisper import WhisperModel

            last_error: Exception | None = None
            for device, compute_type in self._candidates():
                try:
                    model = WhisperModel(
                        str(self.model_dir),
                        device=device,
                        compute_type=compute_type,
                        local_files_only=True,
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

    def transcribe(self, audio_16k: np.ndarray, *, language: str = FORCED_LANGUAGE) -> STTResult:
        """Transcrit un signal mono float32 à 16 kHz, toujours en français."""
        del language  # langue forcée en français
        self.load()
        audio = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        duration = audio.size / 16000.0
        t0 = time.perf_counter()
        parts: list[str] = []
        logprobs: list[float] = []
        no_speech: list[float] = []
        with self._lock:
            prompt = self._prompt_provider() if self._prompt_provider is not None else self.initial_prompt
            segments, _info = self._model.transcribe(
                audio,
                language=FORCED_LANGUAGE,
                beam_size=BEAM_SIZE,
                initial_prompt=prompt,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                condition_on_previous_text=False,
                temperature=0.0,
            )
            for seg in segments:
                text_part = str(getattr(seg, "text", "") or "").strip()
                if text_part:
                    parts.append(text_part)
                lp = getattr(seg, "avg_logprob", None)
                if lp is not None:
                    try:
                        logprobs.append(float(lp))
                    except (TypeError, ValueError):
                        pass
                ns = getattr(seg, "no_speech_prob", None)
                if ns is not None:
                    try:
                        no_speech.append(float(ns))
                    except (TypeError, ValueError):
                        pass
            text = " ".join(parts).strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        avg_logprob = sum(logprobs) / len(logprobs) if logprobs else None
        max_no_speech = max(no_speech) if no_speech else None
        confidence = 1.0 if avg_logprob is None else max(0.0, min(1.0, math.exp(avg_logprob)))
        uncertain = bool(
            text
            and (
                (avg_logprob is not None and avg_logprob < -1.05)
                or (max_no_speech is not None and max_no_speech > 0.72)
            )
        )
        return STTResult(
            text=text,
            latency_ms=latency_ms,
            model=self.model_name,
            device=self.active_device,
            duration_s=duration,
            language=FORCED_LANGUAGE,
            confidence=confidence,
            uncertain=uncertain,
            avg_logprob=avg_logprob,
            no_speech_prob=max_no_speech,
        )
