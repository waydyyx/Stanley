"""Configuration et chemins du projet Stanley.

Les réglages utilisateur vivent dans ``data/prefs.json`` (écrits à chaud depuis
l'interface). Les secrets vivent dans ``.env`` (jamais commité).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
LOGS_DIR = DATA_DIR / "logs"
BACKUPS_DIR = DATA_DIR / "backups"
UI_DIST_DIR = ROOT_DIR / "ui" / "dist"
PREFS_PATH = DATA_DIR / "prefs.json"
ENV_PATH = ROOT_DIR / ".env"

HAND_LANDMARKER_MODEL = MODELS_DIR / "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
PIPER_DIR = MODELS_DIR / "piper"
VOSK_DIR = MODELS_DIR / "vosk"
VOSK_MODEL_NAME = "vosk-model-small-fr-0.22"
WHISPER_DIR = MODELS_DIR / "whisper"
DB_PATH = DATA_DIR / "stanley.db"
REPORTS_DIR = DATA_DIR / "rapports"
PORCUPINE_DIR = MODELS_DIR / "porcupine"


class VisionSettings(BaseModel):
    camera_index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 30
    mirror_preview: bool = True
    preview_enabled: bool = True
    num_hands: int = 2  # 2 mains : nécessaire pour la manipulation 3D à venir
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.6
    min_tracking_confidence: float = 0.6


class GestureSettings(BaseModel):
    """Seuils validés par l'utilisateur. Modifiables dans l'interface."""

    # Pincement : distance pouce-index normalisée par la taille de la main
    pinch_enter_ratio: float = 0.28
    pinch_exit_ratio: float = 0.38
    pinch_confirm_ms: int = 150
    pinch_release_ms: int = 120

    # Main ouverte / poing
    min_open_fingers: int = 4
    open_confirm_ms: int = 180
    fist_confirm_ms: int = 220
    require_palm_facing: bool = True
    # MediaPipe suppose une image miroir (selfie) ; notre flux caméra ne l'est
    # pas, donc on inverse son étiquette gauche/droite.
    flip_handedness_label: bool = True

    # Filtrage temporel
    window_frames: int = 7
    enter_fraction: float = 0.70
    exit_fraction: float = 0.40
    pinch_window_frames: int = 5
    pinch_enter_fraction: float = 0.70
    pinch_exit_fraction: float = 0.40

    # Anti-rebond / fermeture automatique
    cooldown_ms: int = 350
    hand_lost_close_ms: int = 1200
    fist_close_ms: int = 250


class AudioSettings(BaseModel):
    # Périphériques : None = valeurs par défaut du système.
    input_device: int | None = None
    output_device: int | None = None
    # La caméra EMEET PIXY ne délivre un signal qu'à 48 kHz ; on rééchantillonne
    # ensuite à 16 kHz pour la reconnaissance vocale.
    sample_rate: int = 48000
    stt_rate: int = 16000
    stt_model: str = "small"
    stt_device: str = "auto"  # auto | cuda | cpu
    tts_voice: str = "fr_FR-siwis-medium"
    tts_enabled: bool = True
    voice_answers: bool = True
    wakeword: str = "auto"  # auto | porcupine | vosk | off
    vad_threshold: float = 0.006
    silence_ms: int = 900
    max_record_s: float = 12.0


class AISettings(BaseModel):
    provider_order: list[Literal["groq", "gemini", "ollama"]] = Field(
        default_factory=lambda: ["groq", "gemini", "ollama"]
    )


class Settings(BaseModel):
    vision: VisionSettings = Field(default_factory=VisionSettings)
    gestures: GestureSettings = Field(default_factory=GestureSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    ai: AISettings = Field(default_factory=AISettings)


_lock = threading.Lock()
_cache: Settings | None = None


def load_settings() -> Settings:
    """Charge les préférences depuis data/prefs.json (crée le fichier au besoin)."""
    global _cache
    with _lock:
        if _cache is not None:
            return _cache.model_copy(deep=True)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        settings = Settings()
        if PREFS_PATH.exists():
            try:
                settings = Settings.model_validate_json(PREFS_PATH.read_text("utf-8"))
            except Exception:  # fichier corrompu -> on repart sur les défauts
                settings = Settings()
        PREFS_PATH.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
        _cache = settings
        return settings.model_copy(deep=True)


def save_settings(settings: Settings) -> None:
    global _cache
    with _lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        PREFS_PATH.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
        _cache = settings.model_copy(deep=True)


def reset_settings() -> Settings:
    global _cache
    with _lock:
        _cache = None
    return load_settings()


def load_env() -> None:
    """Charge .env s'il existe, sans écraser les variables déjà définies."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=False)


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()
