"""Contrôle PTZ (Pan/Tilt/Zoom) UVC pour caméra motorisée Emeet PIXY.

La caméra expose ses moteurs via les propriétés UVC standard de la capture
déjà ouverte par le pipeline vision (``cv2.CAP_PROP_PAN`` / ``TILT`` / ``ZOOM``).
``cv2.VideoCapture`` n'est pas sûr entre threads : les ordres sont donc mis en
file par les appelants (API, mode suivi, mode autonome) et exécutés uniquement
par le thread vision via ``service(cap)`` — au plus un ordre toutes les 200 ms.

Calibration mesurée sur l'EMEET PIXY (index 0, backend DSHOW) :
- pan positif  → l'image se décale vers la droite → la caméra tourne à GAUCHE ;
- tilt positif → l'image se décale vers le bas    → la caméra MONTE.

Limites logicielles réglables : pan -90..90, tilt -30..30, zoom 1..10
(constructeur ou variables d'environnement ``STANLEY_PTZ_*``).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import cv2

logger = logging.getLogger("stanley.vision.camera_ptz")

Mode = Literal["off", "follow", "autonomous"]


def _env_float(key: str, default: float) -> float:
    raw = os.environ.get(key, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


# Valeurs par défaut réglables (surchargées par le constructeur ou l'environnement).
PAN_MIN = _env_float("STANLEY_PTZ_PAN_MIN", -90.0)
PAN_MAX = _env_float("STANLEY_PTZ_PAN_MAX", 90.0)
TILT_MIN = _env_float("STANLEY_PTZ_TILT_MIN", -30.0)
TILT_MAX = _env_float("STANLEY_PTZ_TILT_MAX", 30.0)
ZOOM_MIN = _env_float("STANLEY_PTZ_ZOOM_MIN", 1.0)
ZOOM_MAX = _env_float("STANLEY_PTZ_ZOOM_MAX", 10.0)
MIN_ORDER_INTERVAL_S = _env_float("STANLEY_PTZ_MIN_INTERVAL_MS", 200.0) / 1000.0


@dataclass
class CameraPosition:
    pan: float = 0.0      # négatif = droite, positif = gauche
    tilt: float = 0.0     # négatif = bas, positif = haut
    zoom: float = 1.0     # 1.0 à ~10.0


@dataclass(frozen=True)
class _PtzTarget:
    pan: float
    tilt: float
    zoom: float


class CameraController:
    """Interface de contrôle d'une caméra PTZ (base UVC avec file d'ordres)."""

    def __init__(
        self,
        *,
        pan_min: float = PAN_MIN,
        pan_max: float = PAN_MAX,
        tilt_min: float = TILT_MIN,
        tilt_max: float = TILT_MAX,
        zoom_min: float = ZOOM_MIN,
        zoom_max: float = ZOOM_MAX,
        min_interval_s: float = MIN_ORDER_INTERVAL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._mode: Mode = "off"
        self._enabled = False
        self._position = CameraPosition()
        self._pan_min = float(pan_min)
        self._pan_max = float(pan_max)
        self._tilt_min = float(tilt_min)
        self._tilt_max = float(tilt_max)
        self._zoom_min = float(zoom_min)
        self._zoom_max = float(zoom_max)
        self._min_interval_s = max(0.0, float(min_interval_s))
        self._clock = clock
        # File d'ordres : la cible absolue la plus récente remplace les cibles
        # pas encore envoyées (pas de retard accumulé si les appels s'empilent).
        self._pending: deque[_PtzTarget] = deque()
        self._last_sent_at: float | None = None
        self._last_zoom_applied = 1.0
        self._orders_sent = 0

    # ------------------------------------------------------------------ API
    @property
    def mode(self) -> Mode:
        with self._lock:
            return self._mode

    @property
    def position(self) -> CameraPosition:
        with self._lock:
            return CameraPosition(
                pan=self._position.pan,
                tilt=self._position.tilt,
                zoom=self._position.zoom,
            )

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def orders_sent(self) -> int:
        with self._lock:
            return self._orders_sent

    @property
    def limits(self) -> dict[str, float]:
        return {
            "pan_min": self._pan_min,
            "pan_max": self._pan_max,
            "tilt_min": self._tilt_min,
            "tilt_max": self._tilt_max,
            "zoom_min": self._zoom_min,
            "zoom_max": self._zoom_max,
            "min_interval_s": self._min_interval_s,
        }

    def set_mode(self, mode: Mode) -> None:
        if mode not in ("off", "follow", "autonomous"):
            raise ValueError(f"Mode caméra invalide : {mode!r}")
        with self._lock:
            self._mode = mode
            self._enabled = mode != "off"
        logger.info("Mode caméra PTZ : %s", mode)

    def set_enabled(self, value: bool) -> None:
        with self._lock:
            self._enabled = bool(value)
            if not value:
                self._mode = "off"
        logger.info("Contrôle caméra PTZ : %s", "activé" if value else "désactivé")

    def home(self) -> None:
        """Ramène la caméra au centre (pan=0, tilt=0), sans toucher au zoom."""
        with self._lock:
            self._position.pan = 0.0
            self._position.tilt = 0.0
            self._enqueue_locked()

    def move_to(self, pan: float | None = None, tilt: float | None = None) -> None:
        """Position absolue (limitée aux bornes logicielles)."""
        with self._lock:
            if pan is not None:
                self._position.pan = self._clamp_pan(pan)
            if tilt is not None:
                self._position.tilt = self._clamp_tilt(tilt)
            self._enqueue_locked()

    def move_pan(self, delta: float) -> None:
        """Déplacement horizontal relatif (positif = gauche, négatif = droite)."""
        with self._lock:
            self._position.pan = self._clamp_pan(self._position.pan + delta)
            self._enqueue_locked()

    def move_tilt(self, delta: float) -> None:
        """Déplacement vertical relatif (positif = haut, négatif = bas)."""
        with self._lock:
            self._position.tilt = self._clamp_tilt(self._position.tilt + delta)
            self._enqueue_locked()

    def set_zoom(self, level: float) -> None:
        with self._lock:
            self._position.zoom = max(self._zoom_min, min(self._zoom_max, float(level)))
            self._enqueue_locked()

    # --------------------------------------------------- exécution (thread vision)
    def service(self, cap: object | None, now: float | None = None) -> bool:
        """Exécute au plus un ordre PTZ en attente. À appeler par le thread vision.

        Retourne True si un ordre a été envoyé à la capture.
        """
        if cap is None:
            return False
        now_t = self._clock() if now is None else now
        with self._lock:
            if not self._pending:
                return False
            if (
                self._last_sent_at is not None
                and now_t - self._last_sent_at < self._min_interval_s - 1e-9
            ):
                return False
            target = self._pending.popleft()
            self._last_sent_at = now_t
            self._orders_sent += 1
            last_zoom = self._last_zoom_applied
            if target.zoom != last_zoom:
                self._last_zoom_applied = target.zoom
        ok = True
        try:
            ok = bool(cap.set(cv2.CAP_PROP_PAN, float(target.pan))) and ok  # type: ignore[attr-defined]
            ok = bool(cap.set(cv2.CAP_PROP_TILT, float(target.tilt))) and ok  # type: ignore[attr-defined]
            if target.zoom != last_zoom:
                ok = bool(cap.set(cv2.CAP_PROP_ZOOM, float(target.zoom))) and ok  # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001 - ne jamais tuer le pipeline vision
            logger.warning("Ordre PTZ UVC ignoré : %s", exc)
            return False
        logger.debug("PTZ UVC → pan=%.1f tilt=%.1f (ok=%s)", target.pan, target.tilt, ok)
        return ok

    def clear_pending(self) -> None:
        with self._lock:
            self._pending.clear()

    # ---------------------------------------------------------------- interne
    def _clamp_pan(self, value: float) -> float:
        return max(self._pan_min, min(self._pan_max, float(value)))

    def _clamp_tilt(self, value: float) -> float:
        return max(self._tilt_min, min(self._tilt_max, float(value)))

    def _enqueue_locked(self) -> None:
        target = _PtzTarget(
            pan=self._position.pan,
            tilt=self._position.tilt,
            zoom=self._position.zoom,
        )
        if self._pending:
            self._pending.clear()
        self._pending.append(target)


class UvcCameraController(CameraController):
    """Contrôleur UVC de l'EMEET PIXY : ordres exécutés par ``service(cap)``."""


# Alias historique conservé pour compatibilité des imports.
EmeetCameraController = UvcCameraController


# ---------------------------------------------------------------------------
# Utilitaire : lister les ports série disponibles (endpoint /api/camera/ports)
# ---------------------------------------------------------------------------

try:
    import serial  # type: ignore
    _SERIAL_AVAILABLE = True
except Exception:  # pyserial non installé
    serial = None  # type: ignore[assignment]
    _SERIAL_AVAILABLE = False


def list_serial_ports() -> list[str]:
    """Retourne la liste des ports série disponibles."""
    if not _SERIAL_AVAILABLE:
        return []
    try:
        import serial.tools.list_ports  # type: ignore

        return [p.device for p in serial.tools.list_ports.comports()]
    except Exception:
        return []
