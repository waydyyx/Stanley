"""Regard contextuel : orienter la caméra vers l'utilisateur (outil agent).

Réutilise le détecteur de visage MediaPipe et la calibration du suivi de tête.
Chaque correction passe par le gestionnaire caméra en priorité CONVERSATION :
elle préempte le suivi de tête / l'exploration, mais reste soumise au manuel
et à l'arrêt d'urgence.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .camera_manager import CameraManager, Priority
from .camera_ptz import CameraController
from .faces import FaceDetectorWrapper

logger = logging.getLogger("stanley.vision.gaze")

FOV_H_DEG = 66.8
FOV_V_DEG = 50.5
_GAZE_OWNER = "agent:look_at_user"


class GazeController:
    def __init__(
        self,
        camera: CameraManager | CameraController,
        frame_provider: Callable[[], np.ndarray | None],
        *,
        face_detector: Any | None = None,
        detector_factory: Callable[[], Any] | None = None,
        max_steps: int = 5,
        deadzone: float = 0.08,
        settle_s: float = 0.7,
        scan_steps: int = 7,
        identity_service: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        logger_: logging.Logger | None = None,
    ) -> None:
        self._camera = camera
        self._frame_provider = frame_provider
        self._face_detector = face_detector
        self._detector_factory = detector_factory or FaceDetectorWrapper
        self._detector_failed = False
        self._identity_service = identity_service
        self._max_steps = max(1, int(max_steps))
        self._deadzone = float(deadzone)
        self._settle_s = max(0.0, float(settle_s))
        self._scan_steps = max(0, int(scan_steps))
        self._sleep = sleep
        self._log = logger_ or logger
        self._lock = threading.Lock()

    def set_identity_service(self, service: Any | None) -> None:
        with self._lock:
            self._identity_service = service

    def _detect_target(
        self, detector: Any, frame: np.ndarray, identity: str | None = None
    ) -> Any | None:
        """Détecte le visage cible ; filtre par identité locale si demandée."""
        ts = int(time.perf_counter() * 1000.0)
        if not identity or self._identity_service is None:
            return detector.detect_largest(frame, ts)
        detections: list[Any]
        if hasattr(detector, "detect_all"):
            detections = detector.detect_all(frame, ts)
        else:
            largest = detector.detect_largest(frame, ts)
            detections = [largest] if largest is not None else []
        if not detections:
            return None
        wanted = _fold(identity)
        best = None
        best_score = -1.0
        for det in detections:
            try:
                ident = self._identity_service.identify(frame, det)
            except Exception:
                continue
            name = _fold(ident.get("name") or "")
            if ident.get("known") and (name == wanted or wanted in name or name in wanted):
                score = float(ident.get("score", 0.0))
                if score > best_score:
                    best_score = score
                    best = det
        return best

    def _get_detector(self) -> Any | None:
        with self._lock:
            if self._face_detector is not None:
                return self._face_detector
            if self._detector_failed:
                return None
            try:
                self._face_detector = self._detector_factory()
            except Exception as exc:  # noqa: BLE001
                self._detector_failed = True
                self._log.warning("Détecteur visage indisponible pour le regard : %s", exc)
                return None
            return self._face_detector

    def _move_abs(self, owner: str, priority: Priority, pan: float, tilt: float) -> dict:
        """Commande absolue bornée via le gestionnaire (ou le contrôleur brut)."""
        if isinstance(self._camera, CameraManager):
            result = self._camera.move(
                owner=owner,
                priority=priority,
                absolute_pan=pan,
                absolute_tilt=tilt,
            )
            if not result.get("ok"):
                return result
        else:
            self._camera.move_to(pan=pan, tilt=tilt)
        return {"ok": True}

    def _search_faces(self, detector: Any, identity: str | None = None) -> tuple[np.ndarray, Any] | None:
        """Recherche bornée sur toute l'amplitude caméra, sous un bail unique."""
        limits = self._camera.limits
        pan_min, pan_max = float(limits.get("pan_min", -90.0)), float(limits.get("pan_max", 90.0))
        tilt_min, tilt_max = float(limits.get("tilt_min", -30.0)), float(limits.get("tilt_max", 30.0))
        home_pan = max(pan_min, min(pan_max, 0.0))
        home_tilt = max(tilt_min, min(tilt_max, 0.0))
        raw_positions: list[tuple[float, float]] = [
            (home_pan, home_tilt),
            (max(pan_min, min(pan_max, home_pan + 35.0)), home_tilt),
            (max(pan_min, min(pan_max, home_pan - 35.0)), home_tilt),
            (max(pan_min, min(pan_max, home_pan + 70.0)), home_tilt),
            (max(pan_min, min(pan_max, home_pan - 70.0)), home_tilt),
            (home_pan, min(tilt_max, home_tilt + 15.0)),
            (home_pan, max(tilt_min, home_tilt - 15.0)),
        ]
        positions: list[tuple[float, float]] = []
        for pos in raw_positions:
            if pos not in positions:
                positions.append(pos)
        positions = positions[: max(0, self._scan_steps)]
        scan_wait = max(self._settle_s, 1.0) if self._settle_s > 0 else 0.0
        for pan, tilt in positions:
            if isinstance(self._camera, CameraManager) and self._camera.is_emergency:
                return None
            res = self._move_abs(_GAZE_OWNER, Priority.CONVERSATION, pan, tilt)
            if not res.get("ok"):
                return None
            if scan_wait:
                self._sleep(scan_wait)
            try:
                frame = self._frame_provider()
                if frame is None:
                    continue
                face = self._detect_target(detector, frame, identity)
            except Exception:
                face = None
            if face is not None:
                return frame, face
        return None

    def look_at_user(self, identity: str | None = None) -> dict[str, Any]:
        detector = self._get_detector()
        if detector is None:
            return {"ok": False, "found": False, "reason": "detecteur_visage_indisponible"}
        try:
            steps = 0
            last_face = None
            last_reason = "visage_non_detecte"
            searched = False
            pending_scan_face = None
            while steps < self._max_steps:
                if pending_scan_face is not None:
                    face = pending_scan_face
                    pending_scan_face = None
                else:
                    try:
                        frame = self._frame_provider()
                    except Exception as exc:  # noqa: BLE001
                        return {"ok": False, "found": False, "reason": f"frame_indisponible:{exc}"}
                    if frame is None:
                        return {"ok": False, "found": False, "reason": "camera_indisponible"}
                    try:
                        face = self._detect_target(detector, frame, identity)
                    except Exception as exc:  # noqa: BLE001
                        return {"ok": False, "found": False, "reason": f"detection_impossible:{exc}"}
                if face is None and not searched:
                    searched = True
                    found_scan = self._search_faces(detector, identity)
                    if found_scan is None:
                        last_reason = "visage_non_detecte_apres_recherche"
                        break
                    _scan_frame, face = found_scan
                    if face is None:
                        last_reason = "visage_perdu_apres_recherche"
                        break
                if face is None:
                    last_reason = "visage_non_detecte"
                    break
                last_face = face
                dx = float(face.cx) - 0.5
                dy = float(face.cy) - 0.5
                if abs(dx) <= self._deadzone and abs(dy) <= self._deadzone:
                    return {
                        "ok": True,
                        "found": True,
                        "centered": True,
                        "steps": steps,
                        "face": {"cx": round(float(face.cx), 3), "cy": round(float(face.cy), 3)},
                        "position": self._position(),
                    }
                pan_delta = max(-22.0, min(22.0, -dx * FOV_H_DEG * 0.85))
                tilt_delta = max(-14.0, min(14.0, -dy * FOV_V_DEG * 0.85))
                steps += 1
                if isinstance(self._camera, CameraManager):
                    result = self._camera.move(
                        owner=_GAZE_OWNER,
                        priority=Priority.CONVERSATION,
                        pan=pan_delta,
                        tilt=tilt_delta,
                    )
                    if not result.get("ok"):
                        return {
                            "ok": False,
                            "found": True,
                            "centered": False,
                            "steps": steps,
                            "reason": str(result.get("reason", "mouvement_refuse")),
                            "position": result.get("position"),
                        }
                else:
                    self._camera.move_pan(pan_delta)
                    self._camera.move_tilt(tilt_delta)
                if self._settle_s:
                    self._sleep(self._settle_s)
                last_reason = "non_centre"
            if last_face is None:
                return {"ok": False, "found": False, "centered": False, "steps": steps, "reason": last_reason}
            # Dernière vérification après le mouvement final.
            try:
                frame = self._frame_provider()
                face = self._detect_target(detector, frame, identity) if frame is not None else None
            except Exception:
                face = None
            centered = bool(
                face is not None
                and abs(float(face.cx) - 0.5) <= self._deadzone
                and abs(float(face.cy) - 0.5) <= self._deadzone
            )
            return {
                "ok": True,
                "found": True,
                "centered": centered,
                "steps": steps,
                "reason": "ok" if centered else "centre_non_confirme",
                "face": None if face is None else {"cx": round(float(face.cx), 3), "cy": round(float(face.cy), 3)},
                "position": self._position(),
            }
        finally:
            if isinstance(self._camera, CameraManager):
                self._camera.release(_GAZE_OWNER, Priority.CONVERSATION)

    def _position(self) -> dict:
        try:
            pos = self._camera.position
            return {"pan": round(pos.pan, 2), "tilt": round(pos.tilt, 2), "zoom": round(pos.zoom, 2)}
        except Exception:
            return {}


def _fold(text: str) -> str:
    import re
    import unicodedata

    raw = unicodedata.normalize("NFKD", str(text or "").lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", raw)).strip()
