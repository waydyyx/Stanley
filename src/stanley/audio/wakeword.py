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
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from ..config import PORCUPINE_DIR, VOSK_DIR, VOSK_MODEL_NAME
from .audio_utils import float_to_pcm16

logger = logging.getLogger("stanley.audio.wake")

# Variantes exactes reconnues par Vosk (petit modèle FR) pour « Stanley ».
_WAKE_WORDS = {
    "stanley",
    "stanly",
    "stanlee",
    "stanlay",
    "stanlei",
    "stanlais",
    "stanlez",
    "stanle",
    "stanli",
    "stanlie",
    "stangley",
    "stengley",
    "stantley",
    "standley",
    "stanleigh",
    "stanleye",
}
# Préfixes partiels émis par Vosk pendant que le mot est encore en cours.
_PARTIAL_WAKE = {"stan", "stanl", "stanle"}
_VOSK_WAKE_GRAMMAR = [
    "stanley", "stanly", "stan lee", "standley", "stanley quelle heure",
    "salut stanley", "hey stanley", "stanley écoute", "stanley ecoute",
    "[unk]",
]
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_ascii(text: str) -> str:
    lowered = (text or "").lower().replace("\u2019", "'")
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _token_matches_wake(token: str, *, allow_partial: bool = True) -> bool:
    if not token:
        return False
    if token in _WAKE_WORDS:
        return True
    if allow_partial and token in _PARTIAL_WAKE:
        return True
    min_len = 5 if allow_partial else 6
    min_ratio = 0.78 if allow_partial else 0.84
    if len(token) >= min_len and token.startswith(("stan", "sten")):
        # Tolère les petites déformations phonétiques de Vosk (stangley, stantley…).
        return SequenceMatcher(None, token, "stanley").ratio() >= min_ratio
    return False


def text_contains_wake(text: str, *, allow_partial: bool = True) -> bool:
    """Retourne True si le texte reconnu contient une variante de « Stanley »."""
    tokens = _TOKEN_RE.findall(_normalize_ascii(text))
    for index, token in enumerate(tokens):
        if _token_matches_wake(token, allow_partial=allow_partial):
            return True
        # « stan ley », « stan lee », « s tanley » : mot coupé en deux tokens.
        if index + 1 < len(tokens):
            joined = token + tokens[index + 1]
            if _token_matches_wake(joined, allow_partial=allow_partial):
                return True
    return False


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
                    self._vosk_recognizer = self._new_vosk_recognizer(KaldiRecognizer)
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

    def _new_vosk_recognizer(self, recognizer_type=None):
        if recognizer_type is None:
            from vosk import KaldiRecognizer as recognizer_type
        try:
            grammar = json.dumps(_VOSK_WAKE_GRAMMAR, ensure_ascii=False)
            return recognizer_type(self._vosk_model, 16000, grammar)
        except Exception as exc:  # noqa: BLE001 - les anciens graphes Vosk refusent parfois la grammaire
            logger.debug("Grammaire wake word Vosk indisponible, reconnaissance standard : %s", exc)
            return recognizer_type(self._vosk_model, 16000)

    @property
    def enabled(self) -> bool:
        return self.method != "off"

    def reset(self) -> None:
        """Réinitialise après un réveil ou changement de mode."""
        self._pending = np.zeros(0, dtype=np.int16)
        self._last_partial = ""
        if self.method == "vosk":
            try:
                self._vosk_recognizer = self._new_vosk_recognizer()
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
        if rec is None:
            return False
        if rec.AcceptWaveform(pcm):
            try:
                text = json.loads(rec.Result()).get("text", "")
            except Exception:  # noqa: BLE001
                text = ""
            # Le partiel précédent peut contenir le mot avant que le résultat final
            # ne soit vidé ou reformulé par Vosk.
            found = text_contains_wake(text, allow_partial=False) or text_contains_wake(self._last_partial, allow_partial=False)
            self.reset()
            return found
        try:
            text = json.loads(rec.PartialResult()).get("partial", "")
        except Exception:  # noqa: BLE001
            text = ""
        if text:
            self._last_partial = text
        return text_contains_wake(text, allow_partial=False)

    def close(self) -> None:
        try:
            if self._porcupine is not None:
                self._porcupine.delete()
        except Exception:  # noqa: BLE001
            pass
        self._porcupine = None
        self._vosk_recognizer = None
        self._vosk_model = None
