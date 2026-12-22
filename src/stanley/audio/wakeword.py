"""Détection du mot de réveil « Stanley », hors-ligne.

Priorité :
1. Porcupine (Picovoice) si PICOVOICE_ACCESS_KEY et un fichier models/porcupine/stanley*.ppn existent
   et que le paquet pvporcupine est installé ;
2. sinon Vosk (reconnaissance vocale française légère, 100 % locale) avec détection du mot ;
3. sinon désactivé (push-to-talk uniquement).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np

from ..config import PORCUPINE_DIR, VOSK_DIR, VOSK_MODEL_NAME
from .audio_utils import float_to_pcm16

logger = logging.getLogger("stanley.audio.wake")

# Variantes reconnues par Vosk (petit modèle FR) pour « Stanley ».
_WAKE_PATTERNS = [
    r"\bstanley\b",
    r"\bstanly\b",
    r"\bstanlay\b",
    r"\bstanlee\b",
    r"\bstan\s*lee\b",
    r"\bstan\s*ley\b",
    r"\bstan\s*le\b",
    r"\bstanl[ée]e?\b",
    r"\bstangley\b",
    r"\bstanley['’]?s\b",
    r"\bsta?nley\b",
]
_WAKE_RE = re.compile("|".join(_WAKE_PATTERNS), re.IGNORECASE)


def text_contains_wake(text: str) -> bool:
    normalized = (text or "").lower().replace("’", "'")
    return bool(_WAKE_RE.search(normalized))


class WakeWordDetector:
    """Détecteur de mot de réveil, alimenté en blocs mono float32 à 16 kHz."""

    def __init__(
        self,
        method: str = "auto",
        *,
        vosk_model_dir: Path | str | None = None,
        porcupine_access_key: str = "",
        porcupine_dir: Path | str | None = None,
    ) -> None:
        self.requested = method
        self.method = "off"
        self.error: str | None = None
        self._vosk_recognizer = None
        self._vosk_model = None
        self._porcupine = None
        self._frame_len = 512
        self._pending = np.zeros(0, dtype=np.int16)
        self._cooldown = 0
        self._last_partial = ""

        if method == "off":
            return

        # 1) Porcupine
        if method in ("auto", "porcupine") and porcupine_access_key:
            ppn = self._find_ppn(Path(porcupine_dir) if porcupine_dir else PORCUPINE_DIR)
            if ppn is not None:
                try:
                    import pvporcupine

                    self._porcupine = pvporcupine.create(
                        access_key=porcupine_access_key, keyword_paths=[str(ppn)]
                    )
                    self._frame_len = int(self._porcupine.frame_length)
                    self.method = "porcupine"
                    logger.info("Wake word Porcupine actif (%s)", ppn.name)
                    return
                except Exception as exc:  # noqa: BLE001
                    self.error = f"Porcupine indisponible : {exc}"
                    logger.warning(self.error)
            elif method == "porcupine":
                self.error = "Fichier .ppn ou clé Picovoice manquant"

        # 2) Vosk
        if method in ("auto", "vosk"):
            root = Path(vosk_model_dir) if vosk_model_dir else VOSK_DIR / VOSK_MODEL_NAME
            if (root / "conf" / "model.conf").exists():
                try:
                    from vosk import KaldiRecognizer, Model, SetLogLevel

                    SetLogLevel(-1)
                    self._vosk_model = Model(str(root))
                    self._vosk_recognizer = KaldiRecognizer(self._vosk_model, 16000)
                    self.method = "vosk"
                    logger.info("Wake word Vosk actif (%s)", root.name)
                    return
                except Exception as exc:  # noqa: BLE001
                    self.error = f"Vosk indisponible : {exc}"
                    logger.warning(self.error)
            elif method == "vosk":
                self.error = f"Modèle Vosk introuvable : {root}"
        else:
            self.error = self.error or "Aucun moteur de wake word disponible"

    @staticmethod
    def _find_ppn(directory: Path) -> Path | None:
        if not directory.exists():
            return None
        candidates = sorted(directory.glob("*stanley*.ppn")) or sorted(directory.glob("*.ppn"))
        return candidates[0] if candidates else None

    @property
    def enabled(self) -> bool:
        return self.method != "off"

    def reset(self) -> None:
        """Réinitialise après un réveil ou changement de mode."""
        self._pending = np.zeros(0, dtype=np.int16)
        self._last_partial = ""
        if self.method == "vosk":
            try:
                from vosk import KaldiRecognizer

                self._vosk_recognizer = KaldiRecognizer(self._vosk_model, 16000)
            except Exception:  # noqa: BLE001
                pass

    def feed(self, samples_16k: np.ndarray) -> bool:
        """Analyse un bloc 16 kHz ; retourne True si le mot de réveil est détecté."""
        if self.method == "off":
            return False
        if self.method == "porcupine":
            return self._feed_porcupine(samples_16k)
        return self._feed_vosk(samples_16k)

    def _feed_porcupine(self, samples_16k: np.ndarray) -> bool:
        pcm = np.frombuffer(float_to_pcm16(samples_16k), dtype="<i2")
        self._pending = np.concatenate([self._pending, pcm])
        detected = False
        while self._pending.size >= self._frame_len:
            frame = self._pending[: self._frame_len]
            self._pending = self._pending[self._frame_len :]
            try:
                if self._porcupine.process(frame.astype(np.int16)) >= 0:
                    detected = True
            except Exception as exc:  # noqa: BLE001
                logger.warning("Porcupine process : %s", exc)
                break
        return detected

    def _feed_vosk(self, samples_16k: np.ndarray) -> bool:
        pcm = float_to_pcm16(samples_16k)
        rec = self._vosk_recognizer
        if rec.AcceptWaveform(pcm):
            text = json.loads(rec.Result()).get("text", "")
            self.reset()
        else:
            text = json.loads(rec.PartialResult()).get("partial", "")
            self._last_partial = text
        if text and text != self._last_partial:
            self._last_partial = text
        if text_contains_wake(text):
            return True
        # Le partiel peut contenir « stanley » sans changer ensuite : on teste à chaque bloc.
        return False

    def close(self) -> None:
        try:
            if self._porcupine is not None:
                self._porcupine.delete()
        except Exception:  # noqa: BLE001
            pass
        self._porcupine = None
        self._vosk_recognizer = None
        self._vosk_model = None
