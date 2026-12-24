"""Vision active : analyse périodique de l'environnement via un modèle VLM local (Ollama).

Capture une frame de la caméra, l'encodé en JPEG, l'envoie à Ollama
(modèle llava:7b) et retourne une description textuelle de ce que la caméra voit.

Deux modes de pilotage de la caméra Emeet PIXY (motorisée) :
- ``follow``   : la caméra te garde centrée (détection de visage)
- ``autonomous`` : observation de la vue courante ; l'exploration réelle est
  décidée par l'agent/le LLM (aucun balayage fixe n'est imposé ici)

Aucune image n'est écrite sur disque : les frames sont encodées en mémoire
et transmises directement à Ollama, puis oubliées.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, Literal

import cv2
import numpy as np
import requests

from .camera_ptz import CameraController, CameraPosition, Mode
from .faces import FaceDetectorWrapper
from .follow import FollowController
from .led import LedController

logger = logging.getLogger("stanley.vision.vlm")

DEFAULT_MODEL = "llava:7b"
OLLAMA_URL = "http://127.0.0.1:11434"

PROMPT_FR = (
    "Décris brièvement ce que tu vois sur cette image, en français, en 1 ou 2 phrases. "
    "Mentionne les personnes, objets, meubles, animaux, couleurs et l'ambiance générale. "
    "Sois concret et simple. Ne parle pas de toi-même, ne dis pas que tu es une IA."
)

PROMPT_AUTONOMOUS_FR = (
    "Tu es Stanley, un assistant personnel avec une caméra motorisée. "
    "Décris ce que tu vois sur cette image en français, en 1 ou 2 phrases. "
    "Sois naturel, un peu familier, comme si tu parlais à quelqu'un que tu connais. "
    "Tu peux faire une petite remarque légère ou une blague sur ce que tu vois, "
    "ou sur la personne si elle est présente. Mentionne les objets, le rangement, "
    "l'ambiance. Ne dis pas que tu es une IA."
)

class VisionActive:
    """Analyse l'environnement à intervalles réguliers via un VLM local."""

    def __init__(
        self,
        bus=None,
        logger: logging.Logger | None = None,
        model: str = DEFAULT_MODEL,
        ollama_url: str = OLLAMA_URL,
        interval_s: float = 10.0,
        camera_controller: CameraController | None = None,
        frame_provider: Callable[[], np.ndarray | None] | None = None,
        face_detector: Any | None = None,
        led_controller: LedController | None = None,
    ) -> None:
        self._bus = bus
        self._log = logger or logging.getLogger("stanley.vision.vlm")
        self._model = model
        self._ollama_url = ollama_url.rstrip("/")
        self._interval_s = interval_s
        self._camera = camera_controller
        self._frame_provider = frame_provider
        self._face_detector = face_detector
        self._face_detector_failed = False
        self._led = led_controller

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._enabled = False
        self._mode: Mode = "off"
        self._last_description: str | None = None
        self._last_error: str | None = None
        self._last_ts: float = 0.0
        self._status: str = "stopped"  # stopped | running | error | model_missing

        # Mode suivi : logique pure FollowController (visage centré)
        self._follow: FollowController | None = (
            FollowController(camera_controller) if camera_controller is not None else None
        )

    # ------------------------------------------------------------------ API
    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @property
    def mode(self) -> Mode:
        with self._lock:
            return self._mode

    def set_enabled(self, value: bool) -> None:
        enabled = bool(value)
        with self._lock:
            self._enabled = enabled
            mode = self._mode
        # Un mode suivi/autonome reste actif même si la case "vision active" est décochée.
        if not enabled and mode == "off":
            self.stop()
        else:
            self.start()

    def set_mode(self, mode: Mode) -> None:
        if mode not in ("off", "follow", "autonomous"):
            self._log.warning("Mode vision invalide ignoré : %r", mode)
            return
        with self._lock:
            self._mode = mode
        if self._camera is not None:
            self._camera.set_mode(mode)
        if mode == "follow" and self._follow is not None:
            self._follow.reset()
        self._sync_led()
        self._wake_event.set()
        self._log.info("Mode vision : %s", mode)
        # Choisir un mode l'active vraiment (même si enabled était False).
        if mode != "off":
            self.start()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._wake_event.clear()
            self._thread = threading.Thread(target=self._run, name="stanley-vlm", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def restart(self) -> None:
        self.stop()
        self.start()

    @property
    def running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def get_status(self) -> dict:
        with self._lock:
            return {
                "enabled": self._enabled,
                "mode": self._mode,
                "status": self._status,
                "model": self._model,
                "last_description": self._last_description,
                "last_error": self._last_error,
                "last_ts": self._last_ts,
                "camera_position": asdict(
                    self._camera.position if self._camera else CameraPosition()
                ),
                "led": self._led.get_status() if self._led is not None else None,
            }

    def _sync_led(self) -> None:
        if self._led is None:
            return
        mode = self._mode
        if mode == "follow":
            self._led.set_state("follow")
        elif mode == "autonomous":
            self._led.set_state("autonomous")
        else:
            self._led.set_state("normal")

    def get_last_description(self) -> str | None:
        with self._lock:
            return self._last_description

    # ---------------------------------------------------------------- interne
    def _wait(self, seconds: float) -> None:
        """Attente interruptible par stop() ou un changement de mode."""
        if seconds > 0:
            self._wake_event.wait(seconds)
        self._wake_event.clear()

    def _capture_frame(self) -> np.ndarray | None:
        """Récupère la dernière frame partagée par le pipeline (sans rouvrir la caméra)."""
        if self._frame_provider is None:
            return None
        try:
            return self._frame_provider()
        except Exception:
            self._log.exception("Erreur lecture frame partagée")
            return None

    def _frame_to_jpeg(self, frame: np.ndarray) -> bytes | None:
        ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None
        return jpeg.tobytes()

    def _get_face_detector(self) -> Any | None:
        if self._face_detector is not None:
            return self._face_detector
        if self._face_detector_failed:
            return None
        try:
            self._face_detector = FaceDetectorWrapper()
        except Exception as exc:  # modèle absent / erreur MediaPipe
            self._face_detector_failed = True
            self._set_error(f"Détecteur de visage indisponible : {exc}")
            return None
        return self._face_detector

    def _describe(self, jpeg: bytes, prompt: str = PROMPT_FR) -> str:
        """Envoie l'image à Ollama et retourne la description."""
        b64 = base64.b64encode(jpeg).decode("ascii")
        payload = {
            "model": self._model,
            "prompt": prompt,
            "images": [b64],
            "stream": False,
        }
        resp = requests.post(f"{self._ollama_url}/api/generate", json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("response", "")).strip()

    def _set_error(self, message: str) -> None:
        with self._lock:
            self._status = "error"
            self._last_error = message
        if self._led is not None:
            self._led.set_state("error")
        self._log.warning("Vision active : %s", message)

    def _set_ok(self) -> None:
        with self._lock:
            self._status = "running"
            self._last_error = None
            mode = self._mode
        # En mode off, l'exploration/le repos pilotés par ProactiveController
        # possèdent la LED : ne pas écraser leur état.
        if mode != "off":
            self._sync_led()

    # ---------------------------------------------------------------- modes
    def _run_follow(self, frame: np.ndarray) -> bool:
        """Mode suivi : recentre la caméra sur le plus grand visage détecté."""
        detector = self._get_face_detector()
        if detector is None or self._camera is None or self._follow is None:
            return False
        now = time.perf_counter()
        face = detector.detect_largest(frame, int(now * 1000.0))
        self._follow.update(face, now)
        return True

    def _run(self) -> None:
        self._status = "running"
        self._log.info(
            "Vision active démarrée (modèle %s, interval %.0f s, caméra=%s)",
            self._model, self._interval_s,
            "oui" if self._camera else "non",
        )

        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            mode = self._mode
            active = self._enabled or mode != "off"
            if not active:
                self._wait(0.5)
                continue

            try:
                frame = self._capture_frame()
                if frame is None:
                    self._set_error("Caméra inaccessible pour l'analyse visuelle")
                    self._wait(min(0.5, self._interval_s))
                    continue

                if mode == "follow" and self._camera is not None:
                    if self._run_follow(frame):
                        self._set_ok()
                    # ~30 Hz : le suivi est réactif sans passer par le VLM
                    self._wait(1.0 / 30.0)
                    continue

                # Mode "off" ou "autonomous" : analyse de la vue courante.
                # Aucun balayage fixe : les mouvements d'exploration sont décidés
                # par l'agent (ProactiveController) via le gestionnaire caméra.
                jpeg = self._frame_to_jpeg(frame)
                if jpeg is None:
                    self._wait(0.2)
                    continue
                description = self._describe(jpeg)
                if description:
                    with self._lock:
                        self._last_description = description
                        self._last_error = None
                        self._last_ts = time.perf_counter()
                        self._status = "running"
                    self._log.info("Description : %s", description)
                    if self._bus is not None:
                        self._bus.publish(
                            {
                                "type": "vision_description",
                                "text": description,
                                "ts": self._last_ts,
                            }
                        )
                else:
                    self._set_error("Réponse vide du modèle vision")

            except requests.exceptions.ConnectionError:
                self._set_error(f"Ollama inaccessible sur {self._ollama_url}. Lance 'ollama serve'.")
            except requests.exceptions.Timeout:
                self._set_error("Délai d'attente dépassé (Ollama).")
            except Exception as exc:  # noqa: BLE001
                self._log.exception("Erreur vision active")
                self._set_error(str(exc))

            # Attente jusqu'au prochain cycle d'analyse (interruptible)
            elapsed = time.perf_counter() - t0
            remaining = max(0.5, self._interval_s - elapsed)
            self._wait(remaining)

        self._status = "stopped"
        self._log.info("Vision active arrêtée")
