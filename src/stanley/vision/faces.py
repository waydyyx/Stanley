"""Détection de visage locale avec le Face Detector MediaPipe (BlazeFace).

Utilisé uniquement par le mode suivi de la caméra. Les images restent en
mémoire : aucune frame n'est écrite sur disque ni envoyée sur le réseau.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision

from ..config import FACE_DETECTOR_MODEL


@dataclass(frozen=True)
class FaceDetection:
    """Visage détecté, coordonnées normalisées 0..1 dans l'image."""

    cx: float
    cy: float
    width: float
    height: float
    score: float = 1.0

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)


def pick_largest_face(detections: Iterable[FaceDetection]) -> FaceDetection | None:
    """Retourne le visage de plus grande aire (None si vide)."""
    best: FaceDetection | None = None
    for det in detections:
        if best is None or det.area > best.area:
            best = det
    return best


class FaceDetectorWrapper:
    """Enveloppe MediaPipe FaceDetector en mode VIDEO (état suivi par timestamp)."""

    def __init__(
        self,
        model_path: Path | str = FACE_DETECTOR_MODEL,
        min_detection_confidence: float = 0.5,
    ) -> None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Modèle de détection de visage absent : {path}. "
                "Lance : .venv\\Scripts\\python.exe scripts\\telecharger_modeles.py face"
            )
        self.model_path = path
        options = mp_vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            min_detection_confidence=float(min_detection_confidence),
        )
        self._detector: Any = mp_vision.FaceDetector.create_from_options(options)
        self._last_ts = 0

    def _detect_raw(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[FaceDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        h, w = frame_bgr.shape[:2]
        if h <= 0 or w <= 0:
            return []
        # Timestamp strictement croissant requis par le mode VIDEO.
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._detector.detect_for_video(image, ts)

        detections: list[FaceDetection] = []
        for det in getattr(result, "detections", None) or []:
            bb = getattr(det, "bounding_box", None)
            if bb is None:
                continue
            fw = float(bb.width) / float(w)
            fh = float(bb.height) / float(h)
            if fw <= 0.0 or fh <= 0.0:
                continue
            categories = getattr(det, "categories", None) or []
            score = float(categories[0].score) if categories else 1.0
            cx = (float(bb.origin_x) + float(bb.width) / 2.0) / float(w)
            cy = (float(bb.origin_y) + float(bb.height) / 2.0) / float(h)
            detections.append(
                FaceDetection(
                    cx=float(np.clip(cx, 0.0, 1.0)),
                    cy=float(np.clip(cy, 0.0, 1.0)),
                    width=min(1.0, fw),
                    height=min(1.0, fh),
                    score=score,
                )
            )
        # Plus grand visage d'abord.
        detections.sort(key=lambda d: d.area, reverse=True)
        return detections

    def detect_all(
        self, frame_bgr: np.ndarray, timestamp_ms: int, max_faces: int | None = None
    ) -> list[FaceDetection]:
        """Tous les visages détectés, triés par aire décroissante."""
        detections = self._detect_raw(frame_bgr, timestamp_ms)
        if max_faces is not None:
            detections = detections[: max(0, int(max_faces))]
        return detections

    def detect_largest(
        self, frame_bgr: np.ndarray, timestamp_ms: int
    ) -> FaceDetection | None:
        """Détecte le plus grand visage de la frame (coordonnées normalisées)."""
        detections = self._detect_raw(frame_bgr, timestamp_ms)
        return pick_largest_face(detections)

    def close(self) -> None:
        detector = getattr(self, "_detector", None)
        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass
            self._detector = None

    def __enter__(self) -> "FaceDetectorWrapper":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
