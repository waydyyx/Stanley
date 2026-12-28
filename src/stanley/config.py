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
from pydantic import BaseModel, Field, model_validator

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
FACE_DETECTOR_MODEL = MODELS_DIR / "blaze_face_short_range.tflite"
FACE_DETECTOR_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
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

    @model_validator(mode="after")
    def _keep_hysteresis(self) -> "GestureSettings":
        # Sortie <= entrée : le pincement clignote. On garde toujours une marge.
        if self.pinch_exit_ratio < self.pinch_enter_ratio + 0.05:
            self.pinch_exit_ratio = self.pinch_enter_ratio + 0.05
        return self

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
    vad_threshold: float = Field(default=0.006, ge=0.0005, le=0.2)
    # Fin de phrase après ~2,5 s de silence pour laisser finir les demandes (réglable).
    silence_ms: int = Field(default=2500, ge=200, le=5000)
    max_record_s: float = Field(default=60.0, ge=1.0, le=60.0)


class AISettings(BaseModel):
    provider_order: list[Literal["groq", "gemini", "ollama"]] = Field(
        default_factory=lambda: ["groq", "gemini", "ollama"]
    )
    temperature: float = 0.4
    max_tokens: int = 700
    groq_model: str = ""
    gemini_model: str = ""
    ollama_model: str = ""
    ollama_url: str = ""
    ollama_think: bool = False


class AgentSettings(BaseModel):
    """Réglages de l'agent incarné (perception, curiosité, exploration, mémoire)."""

    enabled: bool = True
    observation_enabled: bool = True
    # Les remarques spontanées ne parlent jamais sans demande explicite.
    spontaneous_enabled: bool = False
    exploration_enabled: bool = True
    visual_memory_enabled: bool = True
    zoom_enabled: bool = True

    max_tool_steps: int = 6
    observation_interval_s: float = 8.0
    change_threshold: float = 0.035
    spontaneous_cooldown_s: float = 60.0
    spontaneous_min_confidence: float = 0.55
    spontaneous_object_cooldown_s: float = 600.0
    memory_min_confidence: float = 0.55

    exploration_idle_s: float = 25.0
    exploration_interval_s: float = 12.0
    exploration_dwell_s: float = 2.5
    exploration_max_steps: int = 4
    exploration_rest_s: float = 90.0
    exploration_zone_ttl_s: float = 180.0

    search_max_moves: int = 5
    search_timeout_s: float = 40.0
    pointing_confidence: float = 0.6
    pointing_cone_deg: float = 18.0
    pointing_ambiguity_margin: float = 0.12
    manual_hold_s: float = 1.5


class FaceSettings(BaseModel):
    """Détection et reconnaissance faciale locale (descripteurs, jamais d'images)."""

    detection_enabled: bool = True
    detection_confidence: float = 0.5
    max_faces: int = 5
    recognition_enabled: bool = True
    match_threshold: float = 0.78
    enroll_samples: int = 5
    follow_search_max_steps: int = 6


class AppearanceSettings(BaseModel):
    theme: Literal["dark", "light", "bpsr"] = "dark"
    accent: str = "#c5c24d"
    animations: bool = True
    hologram: bool = True


class Scene3DSettings(BaseModel):
    """Environnement 3D partagé (LAB / AR CAM / AR SCREEN)."""

    default_mode: Literal["lab", "ar_cam", "ar_screen"] = "lab"
    marker_size_m: float = 0.10
    marker_dict: Literal["DICT_4X4_50", "DICT_5X5_100", "DICT_6X6_250"] = "DICT_4X4_50"
    anchor_enabled: bool = True
    anchor_interval_s: float = 0.08
    anchor_lost_after_s: float = 0.6


class ScreenSettings(BaseModel):
    """Observation de l'écran : désactivée par défaut, jamais stockée sur disque."""

    enabled: bool = False
    session_max_s: int = Field(default=60, ge=5, le=600)
    interval_s: float = Field(default=2.0, ge=0.5, le=30.0)
    allow_online: bool = False
    exclusions: list[str] = Field(
        default_factory=lambda: [
            "keepass", "bitwarden", "1password", "dashlane", "lastpass", "kdbx",
            "banque", "bank", "boursorama", "fortuneo", "credit agricole", "societe generale",
            "whatsapp", "telegram", "signal", "messenger", "discord", "slack", "teams",
            "navigation privee", "navigation privée", "incognito", "inprivate",
            "private browsing", "firefox private", "chrome incognito", "edge inprivate",
        ]
    )


class ExperienceSettings(BaseModel):
    """Expérience conversationnelle JARVIS (états, interruption, suivi)."""

    streaming_enabled: bool = True
    followup_window_s: float = Field(default=8.0, ge=0.0, le=60.0)
    barge_in_enabled: bool = True
    voice_progressive: bool = True


class LongMemorySettings(BaseModel):
    enabled: bool = False
    max_items: int = Field(default=300, ge=10, le=5000)
    allow_sensitive: bool = False


class AgendaSettings(BaseModel):
    """Agenda, rappels, minuteurs et briefing matin (données perso off par défaut)."""

    enabled: bool = False
    morning_briefing_enabled: bool = False
    morning_time: str = "07:30"
    weather_locations: list[str] = Field(
        default_factory=lambda: ["Paris 5e Jussieu", "Paris Châtelet", "Saint-Thibault-des-Vignes"]
    )
    briefing_weather: bool = True
    briefing_agenda: bool = True
    briefing_tasks: bool = True
    briefing_emails: bool = True
    reminder_missed_grace_min: int = Field(default=120, ge=5, le=1440)


class WeatherSettings(BaseModel):
    """Météo publique Open-Meteo (aucune clé, lieux par défaut demandés)."""

    enabled: bool = True
    provider: str = "open-meteo"
    timeout_s: float = Field(default=8.0, ge=1.0, le=30.0)


class EmailSettings(BaseModel):
    enabled: bool = False
    provider: str = "gmail"
    account: str = ""
    oauth_client_id: str = ""
    client_secret_ref: str = "stanley_google_client_secret"
    token_ref: str = "stanley_google_oauth"
    drafts_only: bool = True
    max_results: int = Field(default=10, ge=1, le=50)


class WebSearchSettings(BaseModel):
    enabled: bool = False
    provider: str = "duckduckgo"
    max_results: int = Field(default=5, ge=1, le=10)
    timeout_s: float = Field(default=10.0, ge=1.0, le=30.0)


class FilesSettings(BaseModel):
    enabled: bool = False
    allowed_folders: list[str] = Field(default_factory=list)
    max_file_mb: float = Field(default=20.0, ge=0.1, le=200.0)
    max_excerpt_chars: int = Field(default=8000, ge=200, le=100000)


class PCSettings(BaseModel):
    enabled: bool = False
    allowed_apps: dict[str, str] = Field(
        default_factory=lambda: {
            "bloc-notes": "notepad.exe",
            "calculatrice": "calc.exe",
            "navigateur": "msedge.exe",
            "explorateur": "explorer.exe",
            "paint": "mspaint.exe",
        }
    )
    allowed_sites: list[str] = Field(
        default_factory=lambda: [
            "https://www.google.com",
            "https://duckduckgo.com",
            "https://www.wikipedia.org",
        ]
    )
    volume_step: int = Field(default=10, ge=2, le=50)
    require_confirmation: bool = True


class VoiceIDSettings(BaseModel):
    """Reconnaissance vocale locale de confort (jamais une sécurité)."""

    enabled: bool = False
    match_threshold: float = Field(default=0.82, ge=0.50, le=0.99)
    enroll_samples: int = Field(default=3, ge=2, le=10)
    guest_mode: bool = True
    max_seconds_per_sample: float = Field(default=5.0, ge=1.0, le=15.0)


class BlenderSettings(BaseModel):
    """Pont Blender local authentifié (LAB reste l'éditeur principal)."""

    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = Field(default=8766, ge=1024, le=65535)
    token_name: str = "stanley_blender_bridge"
    timeout_s: float = Field(default=5.0, ge=1.0, le=30.0)
    export_subdir: str = "exports"


class SelfImproveSettings(BaseModel):
    """Auto-amélioration encadrée (worktree isolé, allowlist/denylist, rollback)."""

    enabled: bool = True
    tier: Literal["safe", "extended", "full"] = "safe"


class Settings(BaseModel):
    # Version des préférences pour les migrations ponctuelles (B4 notamment).
    prefs_version: int = 2
    vision: VisionSettings = Field(default_factory=VisionSettings)
    gestures: GestureSettings = Field(default_factory=GestureSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    ai: AISettings = Field(default_factory=AISettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    faces: FaceSettings = Field(default_factory=FaceSettings)
    appearance: AppearanceSettings = Field(default_factory=AppearanceSettings)
    scene3d: Scene3DSettings = Field(default_factory=Scene3DSettings)
    screen: ScreenSettings = Field(default_factory=ScreenSettings)
    experience: ExperienceSettings = Field(default_factory=ExperienceSettings)
    long_memory: LongMemorySettings = Field(default_factory=LongMemorySettings)
    agenda: AgendaSettings = Field(default_factory=AgendaSettings)
    weather: WeatherSettings = Field(default_factory=WeatherSettings)
    email: EmailSettings = Field(default_factory=EmailSettings)
    web_search: WebSearchSettings = Field(default_factory=WebSearchSettings)
    files: FilesSettings = Field(default_factory=FilesSettings)
    pc: PCSettings = Field(default_factory=PCSettings)
    voice_id: VoiceIDSettings = Field(default_factory=VoiceIDSettings)
    blender: BlenderSettings = Field(default_factory=BlenderSettings)
    self_improve: SelfImproveSettings = Field(default_factory=SelfImproveSettings)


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
                raw = json.loads(PREFS_PATH.read_text("utf-8"))
                settings = Settings.model_validate(raw)
                raw_version = int(raw.get("prefs_version", 0) or 0) if isinstance(raw, dict) else 0
                # B4 : les anciennes préférences enregistrées avec les remarques
                # spontanées actives sont migrées une seule fois vers « désactivé ».
                if raw_version < 1:
                    settings.agent.spontaneous_enabled = False
                if raw_version < 2:
                    # Écoute complète : les anciennes préférences coupaient la parole
                    # après ~0,9 s de pause et 12 s maximum.
                    if settings.audio.silence_ms <= 1200:
                        settings.audio.silence_ms = 2500
                    if settings.audio.max_record_s <= 12.0:
                        settings.audio.max_record_s = 60.0
                    settings.prefs_version = 2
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


# ------------------------------------------------------------------ secrets
SECRET_KEYS = {
    "groq": "GROQ_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "picovoice": "PICOVOICE_ACCESS_KEY",
}


def mask_secret(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        return ""
    if len(raw) <= 4:
        return "••••"
    return f"••••{raw[-4:]}"


def secret_status() -> dict[str, dict[str, object]]:
    """État masqué des clés (jamais la valeur complète)."""
    out: dict[str, dict[str, object]] = {}
    for provider, key in SECRET_KEYS.items():
        value = env(key)
        out[provider] = {"configured": bool(value), "masked": mask_secret(value), "env": key}
    return out


def _upsert_env_file(key: str, value: str) -> None:
    """Met à jour une clé dans .env sans toucher aux autres lignes."""
    lines: list[str] = []
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()
    replaced = False
    out: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(f"{key}=") or stripped.startswith(f"export {key}="):
            if value:
                out.append(f"{key}={value}")
            replaced = True
        else:
            out.append(line)
    if not replaced and value:
        out.append(f"{key}={value}")
    ENV_PATH.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")


def set_secret(provider: str, value: str | None) -> dict[str, object]:
    """Enregistre (ou efface) une clé dans .env et l'environnement courant."""
    key = SECRET_KEYS.get(provider.strip().lower())
    if key is None:
        raise KeyError(f"fournisseur_inconnu:{provider}")
    clean = (value or "").strip()
    if clean:
        os.environ[key] = clean
        _upsert_env_file(key, clean)
    else:
        os.environ.pop(key, None)
        _upsert_env_file(key, "")
    return secret_status()[provider.strip().lower()]


def apply_ai_settings(settings: AISettings) -> None:
    """Répercute les réglages IA modèles dans l'environnement des fournisseurs."""
    mapping = {
        "GROQ_MODEL": settings.groq_model.strip(),
        "GEMINI_MODEL": settings.gemini_model.strip(),
        "OLLAMA_MODEL": settings.ollama_model.strip(),
        "OLLAMA_URL": settings.ollama_url.strip(),
        "OLLAMA_THINK": "1" if settings.ollama_think else "0",
        "LLM_PROVIDER_ORDER": ",".join(settings.provider_order),
        "LLM_TEMPERATURE": str(settings.temperature),
        "LLM_MAX_TOKENS": str(max(64, int(settings.max_tokens))),
    }
    for key, value in mapping.items():
        if value:
            os.environ[key] = value
